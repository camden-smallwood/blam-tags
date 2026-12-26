//! Array elements written through a counter whose value is known.
//!
//! Halo 4's light arrays are filled as `lights[data.count] = light;
//! data.count++;`, from functions the entry calls in order. Direct3D's
//! compiler inlines them and writes to `lights[0]`. Metal's compiler faults on
//! the counted write, with the bounds check naga puts around it, on some
//! machines. So the entry is run here on what is known of its whole numbers,
//! and an index that has one value every time it is reached is written as that
//! number. What is not proven keeps its counter.

use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet};
use std::sync::Arc;

use super::emit::{outlives_its_loop, visit_expression, visit_statements};
use super::parse::{Direction, Expression, Function, Program, Scalar, Statement, Type, Variable};
use super::pre::number_value;

/// Expressions looked at before a program is left as it is.
const MOST_STEPS: usize = 1_000_000;
/// Functions open at once: HLSL has no recursion.
const MOST_OPEN: usize = 64;

/// The indices of the elements written, by the place of their expression in
/// `program`, that are one number however `entry` runs.
pub(super) fn known_indices(program: &Program, entry: &Function) -> HashMap<*const Expression, usize> {
    if !writes_by_counter(program, entry) {
        return HashMap::new();
    }
    let mut run = Run {
        program,
        flags: flags(program),
        state: Some(State::new()),
        scopes: Vec::new(),
        next: program.globals.len(),
        frames: Vec::new(),
        jumps: Vec::new(),
        found: HashMap::new(),
        dead: false,
        steps: 0,
    };
    for (at, global) in program.globals.iter().enumerate().filter(|(_, global)| global.is_static) {
        let value = match &global.init {
            Some(init) => run.expression(init),
            None => number(Some(0)),
        };
        run.write(at, "", &global.name, value);
    }
    run.function(entry, Vec::new());
    if run.is_spent() {
        return HashMap::new();
    }
    let one = |found: Found| usize::try_from(found.live.or(found.dead)??).ok();
    run.found.into_iter().filter_map(|(index, found)| Some((index, one(found)?))).collect()
}

/// Whether `entry`, or what it calls, writes to an element whose index is no
/// number.
fn writes_by_counter(program: &Program, entry: &Function) -> bool {
    let mut open = vec![entry];
    let mut seen: HashSet<&str> = HashSet::new();
    while let Some(function) = open.pop() {
        let mut found = false;
        let mut calls: HashSet<Arc<str>> = HashSet::new();
        visit_statements(&function.body, &mut |_: &Variable| true, &mut |expression: &Expression| match expression {
            Expression::Assign(_, target, _) => found |= has_counted_index(target),
            Expression::Call(name, _) => {
                calls.insert(name.clone());
            }
            _ => {}
        });
        if found {
            return true;
        }
        calls.retain(|name| !seen.contains(&**name));
        for called in program.functions.iter().filter(|function| calls.contains(&function.name)) {
            // Every overload of the name, once.
            seen.insert(&called.name);
            open.push(called);
        }
    }
    false
}

fn has_counted_index(target: &Expression) -> bool {
    match target {
        Expression::Member(inner, _) => has_counted_index(inner),
        Expression::Index(inner, index) => !matches!(&**index, Expression::Number(_)) || has_counted_index(inner),
        _ => false,
    }
}

/// The names of everything declared as a `bool`, which holds 0 or 1 whatever is
/// written to it.
fn flags(program: &Program) -> HashSet<Arc<str>> {
    let mut flags = HashSet::new();
    let mut keep = |variable: &Variable| {
        if matches!(variable.ty, Type::Scalar(Scalar::Bool) | Type::Vector(Scalar::Bool, _) | Type::Matrix(Scalar::Bool, ..)) {
            flags.insert(variable.name.clone());
        }
    };
    for variable in program.globals.iter().chain(program.structs.iter().flat_map(|(_, fields)| fields)) {
        keep(variable);
    }
    for function in &program.functions {
        for parameter in &function.parameters {
            keep(&parameter.variable);
        }
        visit_statements(
            &function.body,
            &mut |variable: &Variable| {
                keep(variable);
                true
            },
            &mut |_: &Expression| {},
        );
    }
    flags
}

/// What is known of a value: its own whole number under the empty path, and
/// those of its members under `.name`. A path that is not there is unknown,
/// but for one below a 0: `(s_data)0` is 0 all the way down.
type Value = BTreeMap<String, Option<i64>>;

fn number(known: Option<i64>) -> Value {
    known.map(|known| (String::new(), Some(known))).into_iter().collect()
}

/// The whole number that `value` is, as an operand.
fn number_of(value: &Value) -> Option<i64> {
    // A vector whose parts differ is not its first entry.
    if value.len() == 1 { value.get("").copied().flatten() } else { None }
}

fn at_path(value: &Value, path: &str) -> Option<i64> {
    if let Some(known) = value.get(path) {
        return *known;
    }
    let mut path = path;
    while let Some(dot) = path.rfind('.') {
        path = &path[..dot];
        if let Some(known) = value.get(path) {
            return known.filter(|known| *known == 0);
        }
    }
    None
}

/// What stands below `path` in a key, if it does.
fn below<'k>(key: &'k str, path: &str) -> Option<&'k str> {
    key.strip_prefix(path).filter(|rest| rest.is_empty() || rest.starts_with('.'))
}

/// Notes one entry, unless what stands above it says the same.
fn note(value: &mut Value, path: String, known: Option<i64>) {
    if at_path(value, &path) != known {
        value.insert(path, known);
    }
}

/// What `value` holds at `path`.
fn part(value: &Value, path: &str) -> Value {
    let mut part = number(at_path(value, path));
    for (key, known) in value {
        if let Some(rest) = below(key, path).filter(|rest| !rest.is_empty()) {
            note(&mut part, rest.to_owned(), *known);
        }
    }
    part
}

fn put(value: &mut Value, path: &str, new: &Value) {
    value.retain(|key, _| below(key, path).is_none());
    note(value, path.to_owned(), new.get("").copied().flatten());
    for (key, known) in new.iter().filter(|(key, _)| !key.is_empty()) {
        note(value, format!("{path}{key}"), *known);
    }
}

/// What is known when it may be either.
fn either(a: &Value, b: &Value) -> Value {
    let mut both = Value::new();
    let paths: BTreeSet<&String> = a.keys().chain(b.keys()).collect();
    for path in paths {
        let (a, b) = (at_path(a, path), at_path(b, path));
        note(&mut both, path.clone(), if a == b { a } else { None });
    }
    both
}

/// Every variable something is known of, by its number: a global's place, or
/// one that its declaration was given.
type State = HashMap<usize, Value>;

/// The state where two ways meet; `None` is a way that nothing takes.
fn meet(a: Option<State>, b: Option<State>) -> Option<State> {
    match (a, b) {
        (Some(a), Some(b)) => {
            let both = a.iter().filter_map(|(at, a)| Some((*at, either(a, b.get(at)?))));
            Some(both.filter(|(_, value)| !value.is_empty()).collect())
        }
        (a, b) => a.or(b),
    }
}

/// What an index was wherever it was reached: `None` before that, then the
/// number, or that there is no one number.
#[derive(Default, Clone, Copy)]
struct Found {
    live: Option<Option<i64>>,
    /// Behind a condition that never holds.
    dead: Option<Option<i64>>,
}

/// A place that can be written.
struct Target<'a> {
    root: usize,
    path: String,
    name: &'a Arc<str>,
    /// Whether it is all of `path`, not an element or some components of it.
    whole: bool,
}

/// A loop's or `switch`'s ways out.
#[derive(Default)]
struct Jumps {
    breaks: Option<State>,
    continues: Option<State>,
    /// A `switch`, which a `continue` passes through.
    is_switch: bool,
}

/// A function's ways out: `None` before the first.
type Returned = Option<(Option<State>, Value)>;

struct Run<'a> {
    program: &'a Program,
    flags: HashSet<Arc<str>>,
    /// `None` where nothing gets to.
    state: Option<State>,
    /// The scopes of the function that runs, innermost last.
    scopes: Vec<HashMap<&'a str, usize>>,
    /// The next variable's number.
    next: usize,
    frames: Vec<Returned>,
    jumps: Vec<Jumps>,
    found: HashMap<*const Expression, Found>,
    /// Whether what runs is behind a condition that never holds.
    dead: bool,
    steps: usize,
}

impl<'a> Run<'a> {
    fn is_spent(&self) -> bool {
        self.steps > MOST_STEPS
    }

    fn root(&self, name: &str) -> Option<usize> {
        let local = self.scopes.iter().rev().find_map(|scope| scope.get(name).copied());
        local.or_else(|| self.program.globals.iter().rposition(|global| &*global.name == name && global.is_static))
    }

    /// The place `target` names, without running anything in it.
    fn target(&self, target: &'a Expression) -> Option<Target<'a>> {
        match target {
            Expression::Name(name) => Some(Target { root: self.root(name)?, path: String::new(), name, whole: true }),
            Expression::Member(inner, name) => {
                let mut place = self.target(inner)?;
                if place.whole && !is_swizzle(name) {
                    place.path.push('.');
                    place.path.push_str(name);
                    place.name = name;
                } else {
                    place.whole = false;
                }
                Some(place)
            }
            Expression::Index(inner, _) => Some(Target { whole: false, ..self.target(inner)? }),
            _ => None,
        }
    }

    fn write(&mut self, root: usize, path: &str, name: &Arc<str>, value: Value) {
        let Some(state) = &mut self.state else { return };
        let is_flag = self.flags.contains(name) && number_of(&value).is_some_and(|known| !matches!(known, 0 | 1));
        let value = if is_flag { Value::new() } else { value };
        let place = state.entry(root).or_default();
        put(place, path, &value);
        if place.is_empty() {
            state.remove(&root);
        }
    }

    /// Writes `value` to `target`. What is no whole place is unknown after.
    fn assign(&mut self, target: &'a Expression, value: Value) {
        if let Expression::Construct(_, parts) | Expression::List(parts) = target {
            for part in parts {
                self.assign(part, Value::new());
            }
            return;
        }
        // `f((Shorter)s)`: some of `s` comes back changed.
        if let Expression::Cast(_, inner) = target {
            self.assign(inner, Value::new());
            return;
        }
        if let Some(place) = self.target(target) {
            let value = if place.whole { value } else { Value::new() };
            self.write(place.root, &place.path, place.name, value);
        }
    }

    /// Notes the indices in `target`. One that does something is run once,
    /// where `runs`, and is never a number.
    fn indices(&mut self, target: &'a Expression, runs: bool) {
        match target {
            Expression::Member(inner, _) => self.indices(inner, runs),
            Expression::Index(inner, index) => {
                self.indices(inner, runs);
                let mut acts = false;
                visit_expression(index, &mut |inner: &Expression| {
                    acts |= match inner {
                        Expression::Assign(..) | Expression::Call(..) | Expression::Method(..) => true,
                        Expression::Unary(mark, _) | Expression::Postfix(mark, _) => matches!(&**mark, "++" | "--"),
                        _ => false,
                    };
                });
                let value = if acts && !runs { Value::new() } else { self.expression(index) };
                let known = if acts { None } else { number_of(&value) };
                if self.state.is_none() || matches!(&**index, Expression::Number(_)) {
                    return;
                }
                let found = self.found.entry(std::ptr::from_ref(&**index)).or_default();
                let seen = if self.dead { &mut found.dead } else { &mut found.live };
                *seen = Some(match *seen {
                    Some(before) if before != known => None,
                    _ => known,
                });
            }
            Expression::Construct(_, parts) => {
                for part in parts {
                    self.indices(part, runs);
                }
            }
            _ => {}
        }
    }

    fn expression(&mut self, expression: &'a Expression) -> Value {
        self.steps += 1;
        if self.is_spent() {
            return Value::new();
        }
        match expression {
            Expression::Number(text) => number(number_value(text)),
            Expression::Name(name) => match &**name {
                "true" => number(Some(1)),
                "false" => number(Some(0)),
                _ => self.root(name).and_then(|root| self.state.as_ref()?.get(&root).cloned()).unwrap_or_default(),
            },
            Expression::Unary(mark, value) | Expression::Postfix(mark, value) if matches!(&**mark, "++" | "--") => {
                self.indices(value, true);
                let before = number_of(&self.read(value));
                let after = number(before.and_then(|before| arithmetic(if &**mark == "++" { "+" } else { "-" }, before, 1)));
                self.assign(value, after.clone());
                if matches!(expression, Expression::Unary(..)) { after } else { number(before) }
            }
            Expression::Unary(mark, value) => {
                let value = number_of(&self.expression(value));
                number(value.and_then(|value| match &**mark {
                    "-" => value.checked_neg(),
                    "+" => Some(value),
                    "!" => Some(i64::from(value == 0)),
                    _ => None,
                }))
            }
            Expression::Postfix(_, value) => {
                self.expression(value);
                Value::new()
            }
            Expression::Binary(mark, left, right) => {
                let left = number_of(&self.expression(left));
                // The right side of these may not run.
                let before = if matches!(&**mark, "&&" | "||") { self.state.clone() } else { None };
                let right = number_of(&self.expression(right));
                if before.is_some() {
                    self.state = meet(before, self.state.take());
                }
                number(match (&**mark, left, right) {
                    ("&&", Some(0), _) | ("&&", _, Some(0)) | ("||", Some(0), Some(0)) => Some(0),
                    ("&&", Some(_), Some(_)) => Some(1),
                    ("||", Some(known), _) | ("||", _, Some(known)) if known != 0 => Some(1),
                    (mark, Some(left), Some(right)) => arithmetic(mark, left, right),
                    _ => None,
                })
            }
            Expression::Assign(mark, target, value) => {
                // Before and after the value: which comes first is the
                // compiler's to choose.
                self.indices(target, true);
                let value = self.expression(value);
                self.indices(target, false);
                let value = match mark.strip_suffix('=') {
                    Some("") => value,
                    operator => {
                        let before = number_of(&self.read(target));
                        number(operator.and_then(|operator| arithmetic(operator, before?, number_of(&value)?)))
                    }
                };
                self.assign(target, value.clone());
                value
            }
            Expression::Ternary(condition, first, second) => {
                let condition = number_of(&self.expression(condition));
                let [first, second] = [first, second].map(|side| {
                    let before = self.state.clone();
                    let value = self.expression(side);
                    self.state = meet(before, self.state.take());
                    value
                });
                match condition {
                    Some(0) => second,
                    Some(_) => first,
                    None => either(&first, &second),
                }
            }
            Expression::Comma(first, second) => {
                self.expression(first);
                self.expression(second)
            }
            Expression::Cast(ty, value) => {
                let value = self.expression(value);
                converted(ty, value)
            }
            Expression::Construct(ty, parts) => {
                let mut values: Vec<Value> = parts.iter().map(|part| self.expression(part)).collect();
                match values.pop() {
                    Some(value) if values.is_empty() && matches!(ty, Type::Scalar(_)) => converted(ty, value),
                    _ => Value::new(),
                }
            }
            Expression::Call(name, arguments) => self.call(name, arguments),
            Expression::Method(object, name, arguments) => {
                self.expression(object);
                self.outside(arguments, &**name == "GetDimensions" || name.starts_with("Interlocked"));
                Value::new()
            }
            Expression::Member(inner, name) => {
                if self.target(expression).is_some_and(|place| place.whole) {
                    return self.read(expression);
                }
                let inner = self.expression(inner);
                if is_swizzle(name) { number(number_of(&inner).filter(|known| *known == 0)) } else { part(&inner, &format!(".{name}")) }
            }
            Expression::Index(object, index) => {
                self.expression(object);
                self.expression(index);
                Value::new()
            }
            Expression::List(items) => {
                for item in items {
                    self.expression(item);
                }
                Value::new()
            }
        }
    }

    /// What is known of a place, without running what is in it.
    fn read(&self, target: &'a Expression) -> Value {
        let place = self.target(target).filter(|place| place.whole);
        place.and_then(|place| Some(part(self.state.as_ref()?.get(&place.root)?, &place.path))).unwrap_or_default()
    }

    /// The arguments of what is no function of the program, which it may write
    /// to where `writes`.
    fn outside(&mut self, arguments: &'a [Expression], writes: bool) {
        for argument in arguments {
            if writes {
                self.indices(argument, false);
            }
            self.expression(argument);
        }
        for argument in arguments.iter().filter(|_| writes) {
            self.assign(argument, Value::new());
        }
    }

    fn call(&mut self, name: &str, arguments: &'a [Expression]) -> Value {
        let program = self.program;
        // Which overload it is takes types; those it can be all run.
        let takes = |function: &&'a Function| {
            let least = function.parameters.iter().filter(|parameter| parameter.variable.init.is_none()).count();
            &*function.name == name && (least..=function.parameters.len()).contains(&arguments.len())
        };
        let functions: Vec<&'a Function> = program.functions.iter().filter(takes).collect();
        if functions.is_empty() {
            self.outside(arguments, matches!(name, "sincos" | "modf" | "frexp") || name.starts_with("Interlocked"));
            return Value::new();
        }
        let mut values = Vec::with_capacity(arguments.len());
        for (at, argument) in arguments.iter().enumerate() {
            if functions.iter().any(|function| function.parameters[at].direction != Direction::In) {
                self.indices(argument, true);
                values.push(self.read(argument));
            } else {
                values.push(self.expression(argument));
            }
        }
        let before = self.state.take();
        let mut ways: Returned = None;
        for function in functions {
            self.state.clone_from(&before);
            let (value, ends) = self.function(function, values.clone());
            for ((parameter, end), argument) in function.parameters.iter().zip(ends).zip(arguments) {
                if parameter.direction != Direction::In {
                    self.assign(argument, end);
                }
            }
            let state = self.state.take();
            ways = Some(match ways {
                Some((other, known)) => (meet(other, state), either(&known, &value)),
                None => (state, value),
            });
        }
        let (state, value) = ways.unwrap_or_default();
        self.state = state;
        value
    }

    /// Runs `function`: what it returns, and what its parameters end as.
    /// Nothing is known of a parameter that gets no value.
    fn function(&mut self, function: &'a Function, values: Vec<Value>) -> (Value, Vec<Value>) {
        if self.frames.len() >= MOST_OPEN {
            self.steps = MOST_STEPS + 1;
        }
        if self.is_spent() {
            return (Value::new(), vec![Value::new(); function.parameters.len()]);
        }
        let first = self.next;
        let scopes = std::mem::replace(&mut self.scopes, vec![HashMap::new()]);
        let jumps = std::mem::take(&mut self.jumps);
        self.frames.push(None);
        let mut values = values.into_iter();
        let mut roots = Vec::with_capacity(function.parameters.len());
        for parameter in &function.parameters {
            let given = match (values.next(), &parameter.variable.init) {
                (Some(value), _) => value,
                (None, Some(init)) => self.expression(init),
                (None, None) => Value::new(),
            };
            let value = if parameter.direction == Direction::Out { Value::new() } else { converted(&parameter.variable.ty, given) };
            roots.push(self.declare(&parameter.variable, value));
        }
        self.statements(&function.body);
        self.leave(Value::new());
        let (state, value) = self.frames.pop().flatten().unwrap_or_default();
        let end = |root: &usize| state.as_ref().and_then(|state| state.get(root)).cloned().unwrap_or_default();
        let ends: Vec<Value> = roots.iter().map(end).collect();
        self.state = state;
        self.forget(first);
        self.jumps = jumps;
        self.scopes = scopes;
        (converted(&function.returns, value), ends)
    }

    fn declare(&mut self, variable: &'a Variable, value: Value) -> usize {
        let root = self.next;
        self.next += 1;
        if let Some(scope) = self.scopes.last_mut() {
            scope.insert(&variable.name, root);
        }
        self.write(root, "", &variable.name, value);
        root
    }

    /// Drops the variables numbered from `first` on.
    fn forget(&mut self, first: usize) {
        if let Some(state) = &mut self.state {
            state.retain(|root, _| *root < first);
        }
    }

    /// The function returns `value` here, if anything gets here.
    fn leave(&mut self, value: Value) {
        let Some(state) = self.state.take() else { return };
        if let Some(frame) = self.frames.last_mut() {
            *frame = Some(match frame.take() {
                Some((other, known)) => (meet(other, Some(state)), either(&known, &value)),
                None => (Some(state), value),
            });
        }
    }

    fn statements(&mut self, statements: &'a [Statement]) {
        for (at, statement) in statements.iter().enumerate() {
            if self.state.is_none() || self.is_spent() {
                return;
            }
            match statement {
                Statement::For(Some(init), condition, step, body) if outlives_its_loop(init, &statements[at + 1..]) => {
                    self.statement(init);
                    self.repeated(condition.as_ref(), step.as_ref(), body);
                }
                _ => self.statement(statement),
            }
        }
    }

    /// Statements in a scope of their own.
    fn scoped(&mut self, statements: &'a [Statement]) {
        let first = self.next;
        self.scopes.push(HashMap::new());
        self.statements(statements);
        self.scopes.pop();
        self.forget(first);
    }

    /// A statement that no run gets to, from `state`.
    fn unreached(&mut self, statement: &'a Statement, state: Option<State>) {
        let outer = std::mem::replace(&mut self.dead, true);
        let live = std::mem::replace(&mut self.state, state);
        // Its ways out are no one's.
        let open = self.frames.len();
        let frames = std::mem::replace(&mut self.frames, vec![None; open]);
        let jumps = std::mem::replace(&mut self.jumps, vec![Jumps::default()]);
        self.scoped(std::slice::from_ref(statement));
        self.jumps = jumps;
        self.frames = frames;
        self.state = live;
        self.dead = outer;
    }

    fn statement(&mut self, statement: &'a Statement) {
        match statement {
            Statement::Declare(variables) => {
                for variable in variables {
                    let value = match &variable.init {
                        Some(init) => self.expression(init),
                        None => Value::new(),
                    };
                    let value = if variable.dimensions.is_empty() { converted(&variable.ty, value) } else { Value::new() };
                    self.declare(variable, value);
                }
            }
            Statement::Expression(expression) => {
                self.expression(expression);
            }
            Statement::Block(statements) => self.scoped(statements),
            Statement::If(condition, then, otherwise) => {
                let known = number_of(&self.expression(condition));
                let then = std::slice::from_ref(&**then);
                let otherwise = otherwise.as_deref().map(std::slice::from_ref).unwrap_or_default();
                let before = self.state.clone();
                let Some(known) = known else {
                    self.scoped(then);
                    let after = std::mem::replace(&mut self.state, before);
                    self.scoped(otherwise);
                    self.state = meet(after, self.state.take());
                    return;
                };
                let (taken, other) = if known == 0 { (otherwise, then) } else { (then, otherwise) };
                if let [other] = other {
                    self.unreached(other, before);
                }
                self.scoped(taken);
            }
            Statement::For(init, condition, step, body) => {
                let first = self.next;
                self.scopes.push(HashMap::new());
                if let Some(init) = init {
                    self.statement(init);
                }
                self.repeated(condition.as_ref(), step.as_ref(), body);
                self.scopes.pop();
                self.forget(first);
            }
            Statement::While(condition, body) => self.repeated(Some(condition), None, body),
            Statement::DoWhile(body, condition) => {
                // Its first time runs without the condition: from then on it
                // is a loop like any other.
                self.jumps.push(Jumps::default());
                self.scoped(std::slice::from_ref(&**body));
                let jumps = self.jumps.pop().unwrap_or_default();
                self.state = meet(self.state.take(), jumps.continues);
                if self.state.is_some() {
                    self.repeated(Some(condition), None, body);
                }
                self.state = meet(self.state.take(), jumps.breaks);
            }
            Statement::Switch(value, cases) => {
                self.expression(value);
                let first = self.next;
                let before = self.state.take();
                self.jumps.push(Jumps { is_switch: true, ..Jumps::default() });
                self.scopes.push(HashMap::new());
                for (_, statements) in cases {
                    self.state = meet(self.state.take(), before.clone());
                    self.statements(statements);
                }
                self.scopes.pop();
                let jumps = self.jumps.pop().unwrap_or_default();
                self.state = meet(meet(self.state.take(), before), jumps.breaks);
                self.forget(first);
            }
            Statement::Return(value) => {
                let value = match value {
                    Some(value) => self.expression(value),
                    None => Value::new(),
                };
                self.leave(value);
            }
            // The other lanes of the quad run on.
            Statement::Discard => {}
            Statement::Break => {
                let state = self.state.take();
                if let Some(jumps) = self.jumps.last_mut() {
                    jumps.breaks = meet(jumps.breaks.take(), state);
                }
            }
            Statement::Continue => {
                let state = self.state.take();
                if let Some(jumps) = self.jumps.iter_mut().rev().find(|jumps| !jumps.is_switch) {
                    jumps.continues = meet(jumps.continues.take(), state);
                }
            }
        }
    }

    /// A loop, until going round it once more says nothing new.
    fn repeated(&mut self, condition: Option<&'a Expression>, step: Option<&'a Expression>, body: &'a Statement) {
        let first = self.next;
        let mut breaks = None;
        let mut head = self.state.clone();
        loop {
            self.state.clone_from(&head);
            let known = match condition {
                Some(condition) => number_of(&self.expression(condition)),
                None => Some(1),
            };
            if known == Some(0) {
                self.unreached(body, head);
                break;
            }
            let out = if known.is_none() { self.state.clone() } else { None };
            self.jumps.push(Jumps::default());
            self.scoped(std::slice::from_ref(body));
            let jumps = self.jumps.pop().unwrap_or_default();
            breaks = meet(breaks, jumps.breaks);
            self.state = meet(self.state.take(), jumps.continues);
            if self.state.is_some()
                && let Some(step) = step
            {
                self.expression(step);
            }
            self.forget(first);
            let next = meet(head.clone(), self.state.take());
            if next == head || self.is_spent() {
                self.state = out;
                break;
            }
            head = next;
        }
        self.state = meet(self.state.take(), breaks);
        self.forget(first);
    }
}

/// `x`, `rgb`, `_m00`: components of a value rather than a member.
fn is_swizzle(name: &str) -> bool {
    let of_a_matrix = name.starts_with('_') && name.bytes().any(|byte| byte.is_ascii_digit());
    of_a_matrix || name.len() <= 4 && name.bytes().all(|byte| b"xyzwrgba".contains(&byte))
}

/// `value` as a `ty`: a struct keeps its members, a number its value.
fn converted(ty: &Type, value: Value) -> Value {
    match ty {
        Type::Named(_) | Type::Array(..) => value,
        Type::Scalar(Scalar::Bool) => number(number_of(&value).map(|known| i64::from(known != 0))),
        Type::Scalar(_) => number(number_of(&value)),
        _ => number(number_of(&value).filter(|known| *known == 0)),
    }
}

/// `left mark right` of whole numbers, where `int`, `uint` and `float` agree.
fn arithmetic(mark: &str, left: i64, right: i64) -> Option<i64> {
    let small = |known: i64| (known.unsigned_abs() < 1 << 24).then_some(known);
    match mark {
        "+" => small(left.checked_add(right)?),
        "-" => small(left.checked_sub(right)?),
        "*" => small(left.checked_mul(right)?),
        // Below zero an `int` and a `uint` compare differently.
        _ if left < 0 || right < 0 => None,
        "==" => Some(i64::from(left == right)),
        "!=" => Some(i64::from(left != right)),
        "<" => Some(i64::from(left < right)),
        "<=" => Some(i64::from(left <= right)),
        ">" => Some(i64::from(left > right)),
        ">=" => Some(i64::from(left >= right)),
        _ => None,
    }
}

#[cfg(test)]
mod tests {
    use super::super::emit::{Stage, TranslateOptions, translate};
    use super::super::naga_check::naga_check;
    use super::super::parse::parse;
    use super::super::pre::tokenize;

    /// Halo 4's lighting data and the functions that fill it.
    const LIGHTS: &str = "\
struct Lights { float4 direction[4]; float4 color[4]; int count; };
struct Common { Lights lighting; float4 other; };
struct Shader { Common common; float3 normal; };
int asked;
Common start() { Common c = (Common)0; c.other = 1.0f; return c; }
Shader init(float3 n) { Shader s = (Shader)0; s.common = start(); s.normal = n; return s; }
void add(inout Lights l, float4 d) { l.direction[l.count] = d; l.color[l.count].rgb = d.rgb; l.color[l.count].a = 1.0f; l.count++; }
float4 total(Lights l) { float4 t = 0.0f; for (int i = 0; i < l.count; ++i) { t += l.direction[i] * l.color[i]; } return t; }
";

    /// The entry with this body, over the light functions.
    fn text(body: &str) -> String {
        let source = format!("{LIGHTS}float4 main_ps(float4 u : TEXCOORD0) : SV_Target {{ {body} }}");
        let program = parse(&tokenize(&source)).unwrap();
        let done = translate(&program, "main_ps", Stage::Pixel, &TranslateOptions::default()).unwrap();
        naga_check(&done.source, Stage::Pixel).unwrap_or_else(|why| panic!("{why}\n{}", done.source));
        done.source
    }

    /// Whether nothing is written through a counter.
    fn folded(text: &str) -> bool {
        !text.contains("direction[l_l.count]") && !text.contains("color[l_l.count]") && !text.contains("[l_n]")
    }

    #[test]
    fn a_count_that_starts_at_zero_is_an_index() {
        let text = text("Shader s = init(u.xyz); add(s.common.lighting, u); return total(s.common.lighting);");
        assert!(folded(&text), "{text}");
        assert!(text.contains("direction[0]") && text.contains("color[0]"), "{text}");
        assert!(text.contains("direction[l_i]"), "a read keeps its counter: {text}");
    }

    #[test]
    fn a_local_counts_in_order() {
        let text = text(
            "float4 kept[3]; int n = 0; kept[n] = u; n += 1; kept[n] = u; n++; n = n - 2; kept[n] = u; kept[1 + 1] = u;\n\
             return kept[asked];",
        );
        assert!(folded(&text), "{text}");
        assert_eq!([0, 1, 2].map(|at| text.matches(&format!("kept[{at}] = ")).count()), [2, 1, 1], "{text}");
    }

    /// Both ways through an `if`, and a side that never runs.
    #[test]
    fn ways_that_agree_are_one_number() {
        for body in [
            "Shader s = init(u.xyz); if (u.x > 0.5f) { s.normal = 1.0f; } else { s.common.other = 2.0f; } add(s.common.lighting, u); return total(s.common.lighting);",
            "Shader s = init(u.xyz); if (s.common.lighting.count > 0) { s.common.lighting.count = 3; } add(s.common.lighting, u); return total(s.common.lighting);",
            "Shader s = init(u.xyz); for (int i = 0; i < 3; i++) { s.normal += u.xyz; } add(s.common.lighting, u); return total(s.common.lighting);",
        ] {
            let text = text(body);
            assert!(folded(&text), "{body}\n{text}");
        }
    }

    #[test]
    fn what_is_not_proven_keeps_its_counter() {
        for body in [
            // Two calls, two values.
            "Shader s = init(u.xyz); add(s.common.lighting, u); add(s.common.lighting, u); return total(s.common.lighting);",
            // One way through adds a light.
            "Shader s = init(u.xyz); if (u.x > 0.5f) { s.common.lighting.count++; } add(s.common.lighting, u); return total(s.common.lighting);",
            // The engine's number.
            "Shader s = init(u.xyz); s.common.lighting.count = asked; add(s.common.lighting, u); return total(s.common.lighting);",
            // A loop's.
            "Shader s = init(u.xyz); for (int i = 0; i < 3; i++) { add(s.common.lighting, u); } return total(s.common.lighting);",
            "float4 kept[3]; for (int n = 0; n < 3; n++) { kept[n] = u; } return kept[asked];",
        ] {
            let text = text(body);
            assert!(!folded(&text), "{body}\n{text}");
        }
    }

    /// What a call writes through a cast is no longer known.
    #[test]
    fn a_number_does_not_outlive_a_write_through_a_cast() {
        let source = "struct Wide { int count; float4 more; };\nstruct Narrow { int count; };\n\
            void add(inout Narrow n) { n.count++; }\n\
            float4 main_ps(float4 u : TEXCOORD0) : SV_Target { float4 kept[3]; Wide w = (Wide)0; add((Narrow)w); kept[w.count] = u; return kept[1]; }";
        let done = translate(&parse(&tokenize(source)).unwrap(), "main_ps", Stage::Pixel, &TranslateOptions::default()).unwrap();
        assert!(done.source.contains("kept[l_w.count] = "), "{}", done.source);
    }

    /// Past the end of the array the number is what Direct3D makes of it.
    #[test]
    fn a_number_past_the_end_is_left() {
        let text = text("float4 kept[2]; int n = 2; kept[n] = u; return kept[asked];");
        assert!(text.contains("kept[l_n]"), "{text}");
    }
}
