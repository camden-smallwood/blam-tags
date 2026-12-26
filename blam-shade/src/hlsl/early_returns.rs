//! Returns that leave a later sample without its derivatives.
//!
//! HLSL gives a sample after `if (behind) return scene;` its derivatives:
//! Direct3D's compiler runs every lane of a quad through it. GLSL, WGSL and
//! Metal leave them undefined once some lanes of the quad have returned. Such
//! a function is written so that every lane runs to its end (`Emitter::run_on`):
//! an early return keeps its value, and the end selects it.
//!
//! What a lane does after it has returned must not show. The function's `out`
//! parameters and the statics it can write are kept with the value, and its own
//! `discard` and `clip` ask first. What cannot be taken back leaves the function
//! as its source has it: a store to a buffer, a `discard` inside a function it
//! calls, a loop that need not end for a lane that has returned.

use std::collections::{HashMap, HashSet};
use std::sync::Arc;

use super::emit::{contains_discard, known_truth, names_written, terminates, visit_expression, visit_statements};
use super::parse::{Direction, Expression, Function, Program, Statement, Type, Variable};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum EarlyReturns {
    /// No sample that takes derivatives runs after a return only some lanes
    /// of a quad take.
    Harmless,
    /// One does: every lane has to run to the end.
    RunOn,
    /// One does, and the function cannot be written that way for this reason.
    Kept(&'static str),
}

const STORES: &str = "a store after an early return";
const CALLED_DISCARD: &str = "a call that can discard after an early return";
const LAST_DISCARD: &str = "a discard at the end after an early return";
const ENDLESS: &str = "a loop without a known end after an early return";
const INSIDE_LOOP: &str = "an early return inside a loop or a switch";
const ARRAY: &str = "an early return of an array";
const HIDDEN: &str = "a local that hides an out parameter, with an early return";

/// What the early returns of `function`, in a pixel stage, do to its samples.
/// `assigned` are the names the program may write.
pub(super) fn early_returns(program: &Program, function: &Function, assigned: &HashSet<Arc<str>>) -> EarlyReturns {
    let mut locals: HashSet<Arc<str>> = function.parameters.iter().filter(|parameter| !parameter.uniform).map(|parameter| parameter.variable.name.clone()).collect();
    let returned: Vec<&str> = function.parameters.iter().filter(|parameter| parameter.direction != Direction::In).map(|parameter| &*parameter.variable.name).collect();
    let mut hidden = false;
    visit_statements(
        &function.body,
        &mut |variable: &Variable| {
            let first = locals.insert(variable.name.clone());
            hidden |= !first && returned.contains(&&*variable.name);
            true
        },
        &mut |_: &Expression| {},
    );
    let mut walk = Walk { program, assigned, locals, known: HashMap::new(), left: false, needed: false, inside_loop: false, obstacle: None };
    walk.statements(&function.body, Place::default());
    if !walk.needed {
        EarlyReturns::Harmless
    } else if walk.inside_loop {
        EarlyReturns::Kept(INSIDE_LOOP)
    } else if matches!(function.returns, Type::Array(..)) {
        EarlyReturns::Kept(ARRAY)
    } else if hidden {
        EarlyReturns::Kept(HIDDEN)
    } else {
        walk.obstacle.map_or(EarlyReturns::RunOn, EarlyReturns::Kept)
    }
}

/// The statics that `function`, or what it calls, may write, by their places in
/// [`Program::globals`].
pub(super) fn statics_written(program: &Program, function: &Function) -> Vec<usize> {
    let mut written = names_written(program, &function.body);
    let mut calls = calls_of(&function.body);
    let mut seen: HashSet<Arc<str>> = HashSet::new();
    while let Some(name) = calls.pop() {
        if !seen.insert(name.clone()) {
            continue;
        }
        for called in program.functions.iter().filter(|function| function.name == name) {
            written.extend(names_written(program, &called.body));
            calls.extend(calls_of(&called.body));
        }
    }
    let globals = program.globals.iter().enumerate();
    globals.filter(|(_, global)| global.is_static && written.contains(&global.name)).map(|(at, _)| at).collect()
}

fn calls_of(statements: &[Statement]) -> Vec<Arc<str>> {
    let mut calls = Vec::new();
    visit_statements(statements, &mut |_: &Variable| true, &mut |expression: &Expression| {
        if let Expression::Call(name, _) = expression {
            calls.push(name.clone());
        }
    });
    calls
}

/// Where a statement stands in its function.
#[derive(Debug, Clone, Copy, Default)]
struct Place {
    /// Not every call reaches it.
    conditional: bool,
    /// The lanes of one quad may part before it.
    varying: bool,
    /// In a loop or a `switch`.
    inside_loop: bool,
}

/// What a call or an expression does that matters here.
#[derive(Debug, Clone, Copy, Default)]
struct Does {
    takes_derivatives: bool,
    obstacle: Option<&'static str>,
}

impl Does {
    fn and(self, other: Self) -> Self {
        Self { takes_derivatives: self.takes_derivatives || other.takes_derivatives, obstacle: self.obstacle.or(other.obstacle) }
    }
}

struct Walk<'a> {
    program: &'a Program,
    assigned: &'a HashSet<Arc<str>>,
    /// The names of the function's own values, whatever block they are in.
    locals: HashSet<Arc<str>>,
    /// The program's functions by name, overloads together.
    known: HashMap<Arc<str>, Does>,
    /// Some lanes of a quad may have returned here.
    left: bool,
    needed: bool,
    inside_loop: bool,
    obstacle: Option<&'static str>,
}

impl Walk<'_> {
    fn statements(&mut self, statements: &[Statement], place: Place) {
        for statement in statements {
            self.statement(statement, place);
            if terminates(statement) {
                break;
            }
        }
    }

    fn statement(&mut self, statement: &Statement, place: Place) {
        match statement {
            Statement::Declare(variables) => {
                for init in variables.iter().filter_map(|variable| variable.init.as_ref()) {
                    self.expression(init);
                }
            }
            Statement::Expression(expression) => self.expression(expression),
            Statement::Block(statements) => self.statements(statements, place),
            Statement::If(condition, then, otherwise) => match known_truth(condition) {
                Some(true) => self.statement(then, place),
                Some(false) => {
                    if let Some(otherwise) = otherwise {
                        self.statement(otherwise, place);
                    }
                }
                None => {
                    self.expression(condition);
                    let inside = Place { conditional: true, varying: place.varying || !self.is_uniform(condition), ..place };
                    let before = self.left;
                    self.statement(then, inside);
                    let after = std::mem::replace(&mut self.left, before);
                    if let Some(otherwise) = otherwise {
                        self.statement(otherwise, inside);
                    }
                    self.left |= after;
                }
            },
            Statement::For(init, condition, step, body) => {
                if let Some(init) = init {
                    self.statement(init, place);
                }
                self.repeated(statement, condition.as_ref(), step.as_ref(), body, place);
            }
            Statement::While(condition, body) | Statement::DoWhile(body, condition) => self.repeated(statement, Some(condition), None, body, place),
            Statement::Switch(value, cases) => {
                self.expression(value);
                let inside = Place { conditional: true, varying: place.varying || !self.is_uniform(value), inside_loop: true };
                for (_, statements) in cases {
                    self.statements(statements, inside);
                }
            }
            Statement::Return(value) => {
                if let Some(value) = value {
                    self.expression(value);
                }
                if place.conditional {
                    self.inside_loop |= place.inside_loop;
                    self.left |= place.varying;
                }
            }
            Statement::Discard => {
                if self.left && !place.conditional {
                    self.obstacle.get_or_insert(LAST_DISCARD);
                }
            }
            Statement::Break | Statement::Continue => {}
        }
    }

    /// A loop's body, twice: what stands before a return in it also runs after
    /// one.
    fn repeated(&mut self, whole: &Statement, condition: Option<&Expression>, step: Option<&Expression>, body: &Statement, place: Place) {
        if self.left && !ends(self.program, whole) {
            self.obstacle.get_or_insert(ENDLESS);
        }
        let varying = place.varying || condition.is_some_and(|condition| !self.is_uniform(condition));
        let inside = Place { conditional: true, varying, inside_loop: true };
        for _ in 0..2 {
            if let Some(condition) = condition {
                self.expression(condition);
            }
            self.statement(body, inside);
            if let Some(step) = step {
                self.expression(step);
            }
        }
    }

    fn expression(&mut self, expression: &Expression) {
        if !self.left {
            return;
        }
        let (mut does, calls) = own(self.program, &mut |visit| visit_expression(expression, visit));
        for name in &calls {
            does = does.and(self.call(name));
        }
        self.needed |= does.takes_derivatives;
        self.obstacle = self.obstacle.or(does.obstacle);
    }

    fn call(&mut self, name: &Arc<str>) -> Does {
        if let Some(known) = self.known.get(name) {
            return *known;
        }
        // HLSL has no recursion; a source that has it is refused later on.
        self.known.insert(name.clone(), Does::default());
        let program = self.program;
        let mut does = Does::default();
        let mut own_function = false;
        for function in program.functions.iter().filter(|function| function.name == *name) {
            own_function = true;
            let (own, calls) = own(program, &mut |visit| visit_statements(&function.body, &mut |_: &Variable| true, visit));
            does = does.and(own);
            for called in &calls {
                does = does.and(self.call(called));
                if matches!(&**called, "clip" | "abort") {
                    does.obstacle.get_or_insert(CALLED_DISCARD);
                }
            }
            if contains_discard(&function.body) {
                does.obstacle.get_or_insert(CALLED_DISCARD);
            }
            if !all_end(program, &function.body) {
                does.obstacle.get_or_insert(ENDLESS);
            }
        }
        if !own_function {
            does.takes_derivatives =
                matches!(&**name, "ddx" | "ddx_fine" | "ddx_coarse" | "ddy" | "ddy_fine" | "ddy_coarse" | "fwidth" | "tex2D" | "tex3D" | "texCUBE");
            does.obstacle = name.starts_with("Interlocked").then_some(STORES);
        }
        self.known.insert(name.clone(), does);
        does
    }

    /// Whether every lane of a draw has the same value of `expression`.
    fn is_uniform(&self, expression: &Expression) -> bool {
        match expression {
            Expression::Number(_) => true,
            Expression::Name(name) => {
                matches!(&**name, "true" | "false")
                    || !self.locals.contains(name) && !self.assigned.contains(name) && self.program.globals.iter().any(|global| global.name == *name)
            }
            Expression::Unary(mark, value) => !matches!(&**mark, "++" | "--") && self.is_uniform(value),
            Expression::Cast(_, value) | Expression::Member(value, _) => self.is_uniform(value),
            Expression::Binary(_, left, right) | Expression::Index(left, right) => self.is_uniform(left) && self.is_uniform(right),
            Expression::Ternary(condition, first, second) => self.is_uniform(condition) && self.is_uniform(first) && self.is_uniform(second),
            Expression::Construct(_, parts) => parts.iter().all(|part| self.is_uniform(part)),
            Expression::Call(name, arguments) => {
                matches!(&**name, "dot" | "abs" | "min" | "max" | "saturate" | "length" | "any" | "all") && arguments.iter().all(|argument| self.is_uniform(argument))
            }
            Expression::Postfix(..) | Expression::Assign(..) | Expression::Comma(..) | Expression::Method(..) | Expression::List(_) => false,
        }
    }
}

/// What the expressions that `visit` goes through do by themselves, and whom
/// they call.
fn own(program: &Program, visit: &mut dyn FnMut(super::emit::Note<'_>)) -> (Does, Vec<Arc<str>>) {
    let mut does = Does::default();
    let mut calls = Vec::new();
    visit(&mut |expression: &Expression| match expression {
        Expression::Call(name, _) => calls.push(name.clone()),
        Expression::Method(_, name, _) => {
            // `SampleCmpLevelZero` too: it is written as a plain sample.
            does.takes_derivatives |=
                matches!(&**name, "Sample" | "SampleBias" | "SampleCmp" | "SampleCmpLevelZero" | "CalculateLevelOfDetail" | "CalculateLevelOfDetailUnclamped");
            if name.starts_with("Interlocked") || name.starts_with("Store") {
                does.obstacle = Some(STORES);
            }
        }
        Expression::Assign(_, target, _) if is_buffer(program, target) => does.obstacle = Some(STORES),
        Expression::Unary(mark, target) | Expression::Postfix(mark, target) if matches!(&**mark, "++" | "--") && is_buffer(program, target) => {
            does.obstacle = Some(STORES);
        }
        _ => {}
    });
    (does, calls)
}

/// Whether `target` is a place in a buffer.
fn is_buffer(program: &Program, target: &Expression) -> bool {
    match target {
        Expression::Name(name) => program.globals.iter().any(|global| global.name == *name && matches!(global.ty, Type::Structured(_) | Type::Texture(_))),
        Expression::Member(inner, _) | Expression::Index(inner, _) => is_buffer(program, inner),
        _ => false,
    }
}

/// Whether every loop in `statements` ends ([`ends`]).
fn all_end(program: &Program, statements: &[Statement]) -> bool {
    statements.iter().all(|statement| match statement {
        Statement::Block(statements) => all_end(program, statements),
        Statement::If(_, then, otherwise) => {
            all_end(program, std::slice::from_ref(then)) && otherwise.as_deref().is_none_or(|otherwise| all_end(program, std::slice::from_ref(otherwise)))
        }
        Statement::For(_, _, _, body) => ends(program, statement) && all_end(program, std::slice::from_ref(body)),
        Statement::While(..) | Statement::DoWhile(..) => false,
        Statement::Switch(_, cases) => cases.iter().all(|(_, statements)| all_end(program, statements)),
        _ => true,
    })
}

/// Whether a loop counts by one step to a limit it does not move, and so ends
/// whatever its values are.
fn ends(program: &Program, statement: &Statement) -> bool {
    let Statement::For(_, Some(condition), Some(step), body) = statement else {
        return false;
    };
    let (counter, up) = match step {
        Expression::Unary(mark, counter) | Expression::Postfix(mark, counter) if matches!(&**mark, "++" | "--") => (counter, &**mark == "++"),
        Expression::Assign(mark, counter, by) if matches!(&**mark, "+=" | "-=") && is_positive(by) => (counter, &**mark == "+="),
        _ => return false,
    };
    let Expression::Name(counter) = &**counter else {
        return false;
    };
    let written = names_written(program, std::slice::from_ref(body));
    !written.contains(counter) && counts_to(condition, counter, up, &written)
}

fn is_positive(number: &Expression) -> bool {
    matches!(number, Expression::Number(text) if text.trim_end_matches(['f', 'F', 'u', 'U']).parse::<f64>().is_ok_and(|value| value > 0.0))
}

/// Whether `condition` stops `counter` at a limit none of `written` is in.
fn counts_to(condition: &Expression, counter: &Arc<str>, up: bool, written: &HashSet<Arc<str>>) -> bool {
    let Expression::Binary(mark, left, right) = condition else {
        return false;
    };
    let is_counter = |side: &Expression| matches!(side, Expression::Name(name) if name == counter);
    let is_limit = |side: &Expression| {
        let mut stands = true;
        visit_expression(side, &mut |inner: &Expression| match inner {
            Expression::Name(name) => stands &= name != counter && !written.contains(name),
            Expression::Number(_) | Expression::Member(..) | Expression::Binary(..) | Expression::Cast(..) => {}
            _ => stands = false,
        });
        stands
    };
    match &**mark {
        "&&" => counts_to(left, counter, up, written) || counts_to(right, counter, up, written),
        "<" | "<=" => up && is_counter(left) && is_limit(right) || !up && is_limit(left) && is_counter(right),
        ">" | ">=" => !up && is_counter(left) && is_limit(right) || up && is_limit(left) && is_counter(right),
        _ => false,
    }
}

#[cfg(test)]
mod tests {
    use super::super::emit::{KEPT_RETURN, Stage, TranslateOptions, Translated, translate};
    use super::super::naga_check::naga_check;
    use super::super::parse::parse;
    use super::super::pre::tokenize;

    const HEAD: &str = "Texture2D t; SamplerState s; float4 limits; bool flag; static float seen;\n";

    fn pixel(source: &str) -> Translated {
        let program = parse(&tokenize(&format!("{HEAD}{source}"))).unwrap();
        let done = translate(&program, "main_ps", Stage::Pixel, &TranslateOptions::default()).unwrap();
        naga_check(&done.source, Stage::Pixel).unwrap_or_else(|why| panic!("{why}\n{}", done.source));
        done
    }

    /// The text of the function `name`.
    fn body<'t>(done: &'t Translated, name: &str) -> &'t str {
        let start = done.source.find(&format!("_{name}(")).unwrap_or_else(|| panic!("no {name}: {}", done.source));
        let rest = &done.source[start..];
        let is_head = |line: &str| {
            let named = line.split_once(" f").is_some_and(|(_, name)| name.starts_with(|c: char| c.is_ascii_digit()));
            line.starts_with("void hlsl_init_globals") || named && line.ends_with('{')
        };
        let end = rest.match_indices('\n').map(|(at, _)| at + 1).find(|&at| rest[at..].lines().next().is_some_and(is_head));
        &rest[..end.unwrap()]
    }

    fn runs_on(done: &Translated) -> bool {
        assert!(!done.source.contains(KEPT_RETURN), "{}", done.source);
        done.source.contains("hlsl_returned")
    }

    /// Halo 3's water: the depth test returns the scene before the samples.
    #[test]
    fn a_sample_after_an_early_return_runs_for_every_lane() {
        let done = pixel(
            "float4 main_ps(float2 u : TEXCOORD0, float4 p : SV_Position) : SV_Target {\n\
                 if (t.Load(int3(p.xy, 0)).r > p.z) { float4 scene = t.Load(int3(p.xy, 0)); return scene; }\n\
                 return t.Sample(s, u);\n\
             }",
        );
        assert!(runs_on(&done));
        let text = body(&done, "main_ps");
        let at = |what: &str| text.find(what).unwrap_or_else(|| panic!("{what}: {text}"));
        assert!(at("hlsl_returned = true;") < at("texture(") && at("texture(") < at("= hlsl_value;"), "{text}");
        assert_eq!(text.matches("return ").count(), 1, "{text}");
    }

    /// Through a function, by `ddx`, and with more than one early return.
    #[test]
    fn every_way_to_take_derivatives_counts() {
        for later in ["helper(u)", "ddx(u).xyxy", "fwidth(u).xyxy", "t.SampleBias(s, u, 1.0f)", "tex2D(pair, u)"] {
            let done = pixel(&format!(
                "Texture2D pair; float4 inner(float2 u) {{ return t.Sample(s, u); }} float4 helper(float2 u) {{ return inner(u); }}\n\
                 float4 main_ps(float2 u : TEXCOORD0) : SV_Target {{\n\
                     if (u.x > 0.5f) {{ if (u.y > 0.5f) return 1.0f; return 0.5f; }}\n\
                     float4 last = {later};\n\
                     return last;\n\
                 }}"
            ));
            assert!(runs_on(&done), "{later}");
            assert_eq!(body(&done, "main_ps").matches("if (!hlsl_returned) {").count(), 2, "{later}");
        }
    }

    /// Reach's interior decals return from a function with `inout` parameters.
    #[test]
    fn what_a_returned_lane_writes_is_taken_back() {
        let done = pixel(
            "void hole(float2 u, inout float4 color, out float3 bump) {\n\
                 bump = 0.0f; color.a = 1.0f;\n\
                 if (dot(u, u) > 0.2f) { return; }\n\
                 seen = 1.0f; bump = 1.0f; clip(u.x - 0.1f);\n\
                 color.rgb = t.Sample(s, u).rgb;\n\
             }\n\
             float4 main_ps(float2 u : TEXCOORD0) : SV_Target { float4 color = 0.0f; float3 bump; hole(u, color, bump); return color + bump.xyzz + seen; }",
        );
        assert!(runs_on(&done));
        let text = body(&done, "hole");
        for (kept, place) in [("hlsl_kept0", "l_color"), ("hlsl_kept1", "l_bump"), ("hlsl_kept2", "g_seen")] {
            let taken = text.find(&format!("{kept} = {place};")).unwrap_or_else(|| panic!("{text}"));
            let given = text.find(&format!("{place} = {kept};")).unwrap_or_else(|| panic!("{text}"));
            assert!(taken < text.find("texture(").unwrap() && given > text.find("texture(").unwrap(), "{text}");
        }
        assert!(text.contains("hlsl_clip((hlsl_returned ? 0.0 : "), "{text}");
    }

    #[test]
    fn a_discard_asks_whether_the_lane_has_returned() {
        let done = pixel(
            "float4 main_ps(float2 u : TEXCOORD0) : SV_Target {\n\
                 if (u.x > 0.5f) return 1.0f;\n\
                 float4 color = t.Sample(s, u);\n\
                 if (color.a < 0.5f) discard;\n\
                 return color;\n\
             }",
        );
        assert!(runs_on(&done) && done.source.contains("if (!hlsl_returned) discard;"), "{}", done.source);
    }

    /// Nothing is written differently without the pattern.
    #[test]
    fn other_returns_stay_as_they_are() {
        for body in [
            // The same for every lane.
            "if (flag) return 1.0f; return t.Sample(s, u);",
            "if (limits.x > 0.5f) return 1.0f; return t.Sample(s, u);",
            "if (4 > 2) return 1.0f; return t.Sample(s, u);",
            // No derivatives after it.
            "float4 c = t.Sample(s, u); if (c.a > 0.5f) return 1.0f; return c * limits;",
            "if (u.x > 0.5f) return 1.0f; return t.SampleLevel(s, u, 0.0f) + t.SampleGrad(s, u, u, u);",
            // The other side of the same `if`.
            "if (u.x > 0.5f) { return 1.0f; } else { return t.Sample(s, u); }",
        ] {
            let done = pixel(&format!("float4 main_ps(float2 u : TEXCOORD0) : SV_Target {{ {body} }}"));
            assert!(!runs_on(&done), "{body}");
        }
    }

    /// A loop that counts to a limit may stand after the return.
    #[test]
    fn a_counted_loop_runs_on() {
        let done = pixel(
            "float4 main_ps(float2 u : TEXCOORD0) : SV_Target {\n\
                 if (u.x > 0.5f) return 1.0f;\n\
                 float4 sum = 0.0f;\n\
                 for (int i = 0; i < 4; i++) { sum += t.Sample(s, u * i); }\n\
                 return sum;\n\
             }",
        );
        assert!(runs_on(&done));
    }

    /// Halo 3's `ssao`: the counter picks the element written, and stays.
    #[test]
    fn a_loop_that_writes_by_its_counter_is_counted() {
        let main = |step: &str| {
            pixel(&format!(
                "float4 main_ps(float2 u : TEXCOORD0) : SV_Target {{\n\
                     if (u.x > 0.5f) return 1.0f;\n\
                     float3 kernel[8];\n\
                     for (int i = 0; i < 8; i++) {{ {step} }}\n\
                     return t.Sample(s, kernel[3].xy);\n\
                 }}"
            ))
        };
        assert!(runs_on(&main("kernel[i].z = u.x; kernel[i].x = dot(u, limits.xy); kernel[i] = reflect(kernel[i], limits.xyz);")));
        assert!(main("i -= 2; kernel[i].z = u.x;").source.contains(super::ENDLESS));
    }

    #[test]
    fn what_cannot_be_taken_back_leaves_the_function_alone() {
        for (body, why) in [
            ("if (u.x > 0.5f) return 1.0f; while (u.x < u.y) { u.x += u.y; } return t.Sample(s, u);", super::ENDLESS),
            ("if (u.x > 0.5f) return 1.0f; gone(u); return t.Sample(s, u);", super::CALLED_DISCARD),
            ("float4 sum = 0.0f; for (int i = 0; i < 4; i++) { if (u.x > i) return sum; sum += t.Sample(s, u); } return sum;", super::INSIDE_LOOP),
        ] {
            let done = pixel(&format!(
                "void gone(float2 u) {{ if (u.y > 0.5f) discard; }}\n\
                 float4 main_ps(float2 u : TEXCOORD0) : SV_Target {{ {body} }}"
            ));
            assert!(!done.source.contains("hlsl_returned"), "{body}");
            assert!(done.source.contains(&format!("{KEPT_RETURN}main_ps: {why}\n")), "{body}\n{}", done.source);
        }
    }
}
