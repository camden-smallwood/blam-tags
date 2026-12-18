//! Type mapping and PyO3 wrapper emission.

use crate::policy::{Policy, Strategy};
use crate::rdoc::{self, impl_members, impl_trait_name, item_cfg_features, Crate};
use serde_json::Value;
use std::collections::{BTreeMap, BTreeSet, HashMap};
use std::fmt::Write as _;

/// A type selected for generation, with everything emission needs.
#[derive(Default)]
pub struct Target {
    /// Fully-qualified Rust path (`blam_tags::math::RealVector3d`).
    pub rust_path: String,
    /// Python class name.
    pub py_name: String,
    /// Generated wrapper struct name (`PyRealVector3d`).
    pub wrapper: String,
    /// Extra Python names bound to this same class.
    pub aliases: Vec<String>,
    /// Concrete generic arguments, for monomorphized types.
    pub generic_args: Vec<String>,
    /// Type-parameter substitutions (`T` → `f32`). A monomorphized type's
    /// fields are declared in terms of its parameters, so without this the
    /// field types resolve to nothing and the class comes out empty.
    pub generic_map: BTreeMap<String, String>,
    /// rustdoc item id.
    pub id: String,
    /// Doc comment.
    pub docs: String,
    /// `true` if this mirrors a fieldless enum rather than wrapping a struct.
    pub is_enum: bool,
    /// `true` if the wrapper is hand-written. Such a type is still registered
    /// so generated code can refer to it by name, but no class is emitted.
    /// The generated code names every such wrapper once (a `size_of` check),
    /// so if `manual/` fails to define it the build breaks loudly rather than
    /// the type silently disappearing from the API.
    pub is_manual: bool,
    /// The `cfg` predicate the type is compiled under (`feature = "iostore"`),
    /// or `None` when it always is.
    pub cfg: Option<String>,
}

/// Each dunder method's Python name, its Rust trait and the operand pairs
/// its impls cover.
type DunderImpls<'a> = BTreeMap<&'a str, (&'a str, Vec<(Mapped, Mapped)>)>;

impl Target {
    /// The Rust path including any concrete generic arguments, for use in
    /// *type* position (`pub blam_tags::math::Bounds<f32>`).
    fn concrete_path(&self) -> String {
        if self.generic_args.is_empty() {
            self.rust_path.clone()
        } else {
            format!("{}<{}>", self.rust_path, self.generic_args.join(", "))
        }
    }

    /// How references to this type cross the boundary.
    fn as_mapped(&self) -> Mapped {
        if self.is_enum {
            Mapped::EnumWrapper {
                wrapper: self.wrapper.clone(),
                rust_path: self.concrete_expr_path(),
            }
        } else {
            Mapped::Wrapper(self.wrapper.clone())
        }
    }

    /// The same path for use in *expression* position — struct literals and
    /// associated-const paths — where generic arguments need a turbofish.
    fn concrete_expr_path(&self) -> String {
        if self.generic_args.is_empty() {
            self.rust_path.clone()
        } else {
            format!("{}::<{}>", self.rust_path, self.generic_args.join(", "))
        }
    }
}

/// How a Rust type crosses into Python.
#[derive(Clone, Debug)]
pub enum Mapped {
    /// A scalar that PyO3 converts natively.
    Prim(String),
    /// A string, and which kind the Rust side has: Python always hands over and
    /// takes back an owned `String`, so the kind decides the conversion each way.
    Str(StrKind),
    /// A generated newtype wrapper class.
    Wrapper(String),
    /// A generated mirror enum. Unlike a newtype wrapper it holds no Rust
    /// value, so conversion goes through `From` in both directions.
    EnumWrapper {
        /// Generated Rust enum name (`PyGame`).
        wrapper: String,
        /// Path of the mirrored `blam-tags` enum.
        rust_path: String,
    },
    /// A sequence. `None` is a `Vec<T>`; `Some(n)` is a fixed-size `[T; n]`,
    /// which Python can only supply as a variable-length list — so the
    /// inbound conversion is fallible and length-checked.
    Seq(Box<Mapped>, Option<usize>),
    /// `Option<T>` → `T | None`.
    Opt(Box<Mapped>),
    /// A tuple.
    Tup(Vec<Mapped>),
    /// A filesystem path. Covers `P: AsRef<Path>` parameters, which PyO3
    /// accepts from `str` or any `os.PathLike`.
    Path,
    /// A borrowed parameter. Recorded rather than erased because the callee
    /// signature decides this: passing an owned value where `&T` is expected
    /// does not compile, and a non-`Clone` wrapper cannot be passed any
    /// other way.
    Ref(Box<Mapped>),
}

/// Which kind of string the Rust side holds.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum StrKind {
    /// `&str`: borrowed in, copied out.
    Borrowed,
    /// `String`: moved both ways.
    Owned,
    /// `Cow<str>`: copied out; taken in as an owned `String`.
    Cow,
}

impl Mapped {
    /// Every generated newtype wrapper this type holds, at any depth (mirror
    /// enums are left out: they always derive `Clone`).
    fn wrappers(&self) -> Vec<&str> {
        match self {
            Mapped::Wrapper(w) => vec![w.as_str()],
            Mapped::Seq(inner, _) | Mapped::Opt(inner) | Mapped::Ref(inner) => inner.wrappers(),
            Mapped::Tup(parts) => parts.iter().flat_map(Mapped::wrappers).collect(),
            Mapped::Prim(_) | Mapped::Str(_) | Mapped::EnumWrapper { .. } | Mapped::Path => Vec::new(),
        }
    }

    /// `true` if a borrow appears anywhere in this type.
    fn holds_ref(&self) -> bool {
        match self {
            Mapped::Ref(_) => true,
            Mapped::Seq(inner, _) | Mapped::Opt(inner) => inner.holds_ref(),
            Mapped::Tup(parts) => parts.iter().any(Mapped::holds_ref),
            Mapped::Prim(_) | Mapped::Str(_) | Mapped::Wrapper(_) | Mapped::EnumWrapper { .. } | Mapped::Path => false,
        }
    }

    /// The type as written in the generated `#[pymethods]` signature.
    pub fn rust_sig(&self) -> String {
        match self {
            Mapped::Prim(p) => p.clone(),
            Mapped::Str(_) => "String".into(),
            Mapped::Wrapper(w) => w.clone(),
            Mapped::EnumWrapper { wrapper, .. } => wrapper.clone(),
            Mapped::Seq(inner, _) => format!("Vec<{}>", inner.rust_sig()),
            Mapped::Opt(inner) => format!("Option<{}>", inner.rust_sig()),
            Mapped::Tup(parts) => format!(
                "({})",
                parts.iter().map(Mapped::rust_sig).collect::<Vec<_>>().join(", ")
            ),
            Mapped::Path => "std::path::PathBuf".into(),
            Mapped::Ref(inner) => match **inner {
                // A pyclass argument crosses as a borrow; everything else is
                // taken owned from Python and borrowed at the call site.
                Mapped::Wrapper(_) | Mapped::EnumWrapper { .. } => {
                    format!("&{}", inner.rust_sig())
                }
                _ => inner.rust_sig(),
            },
        }
    }

    /// The byte sequence this parameter type is, through at most one borrow:
    /// `Some(len)` for `Vec<u8>`, `&[u8]` or `[u8; len]`.
    fn byte_param(&self) -> Option<Option<usize>> {
        match self {
            Mapped::Seq(inner, len) if matches!(&**inner, Mapped::Prim(p) if p == "u8") => Some(*len),
            Mapped::Ref(inner) => match &**inner {
                Mapped::Ref(_) => None,
                other => other.byte_param(),
            },
            _ => None,
        }
    }

    /// The type as written for a *parameter* in the generated signature. A
    /// byte sequence is taken as a `Cow<[u8]>`, which borrows a `bytes`
    /// object's buffer instead of extracting it one Python int at a time as a
    /// `Vec<u8>` would; a list of ints is still accepted, by the slow path.
    pub fn param_sig(&self) -> String {
        match self.byte_param() {
            Some(_) => "std::borrow::Cow<'_, [u8]>".into(),
            None => self.rust_sig(),
        }
    }

    /// [`Self::to_native`] for a value taken through [`Self::param_sig`].
    pub fn param_to_native(&self, expr: &str) -> String {
        match (self, self.byte_param()) {
            (_, None) => self.to_native(expr),
            (Mapped::Ref(_), Some(None)) => format!("&*{expr}"),
            (Mapped::Ref(_), Some(Some(n))) => format!("&__seq_to_array::<_, {n}>({expr}.into_owned())?"),
            (_, Some(None)) => format!("{expr}.into_owned()"),
            (_, Some(Some(n))) => format!("__seq_to_array::<_, {n}>({expr}.into_owned())?"),
        }
    }

    /// Wrap a native Rust value so it can be returned to Python.
    pub fn wrap_native(&self, expr: &str) -> String {
        match self {
            Mapped::Prim(_) => expr.into(),
            // An owned `String` goes over as it is; a borrow or a `Cow` is copied out.
            Mapped::Str(StrKind::Owned) => expr.into(),
            Mapped::Str(StrKind::Borrowed | StrKind::Cow) => format!("{expr}.to_string()"),
            Mapped::Wrapper(w) => format!("{w}({expr})"),
            Mapped::EnumWrapper { wrapper, .. } => format!("{wrapper}::from({expr})"),
            // `[T; N]` needs `.to_vec()`; `Vec<T>` is already owned.
            Mapped::Seq(inner, len) => {
                let base =
                    if len.is_some() { format!("{expr}.to_vec()") } else { expr.into() };
                match **inner {
                    Mapped::Prim(_) => base,
                    _ => format!(
                        "{base}.into_iter().map(|v| {}).collect()",
                        inner.wrap_native("v")
                    ),
                }
            }
            Mapped::Opt(inner) => match **inner {
                Mapped::Prim(_) => expr.into(),
                _ => format!("{expr}.map(|v| {})", inner.wrap_native("v")),
            },
            // `()` is a zero-element tuple. Rebuilding it from its parts
            // would drop `expr` — and when the expression *is* the call
            // being wrapped, that silently deletes the call.
            Mapped::Tup(parts) if parts.is_empty() => expr.into(),
            // Bind the tuple once: `expr` is usually the call itself, and
            // projecting each field out of it would make the call once per
            // field (and move its arguments more than once).
            Mapped::Tup(parts) => {
                let fields = parts
                    .iter()
                    .enumerate()
                    .map(|(i, p)| p.wrap_native(&format!("__t.{i}")))
                    .collect::<Vec<_>>();
                format!("{{ let __t = {expr}; ({}) }}", fields.join(", "))
            }
            Mapped::Path => format!("{expr}.to_path_buf()"),
            // A returned `&[T]` has to be copied out; the borrow cannot
            // outlive the call. Its elements then convert as an owned
            // sequence's do.
            Mapped::Ref(inner) => match &**inner {
                Mapped::Seq(element, _) => match **element {
                    Mapped::Prim(_) => format!("{expr}.to_vec()"),
                    _ => format!(
                        "{expr}.to_vec().into_iter().map(|v| {}).collect()",
                        element.wrap_native("v")
                    ),
                },
                _ => inner.wrap_native(expr),
            },
        }
    }

    /// `true` if converting *into* Rust can fail, which happens exactly when
    /// a fixed-size array is involved: Python hands over a list of arbitrary
    /// length and the arity has to be checked at runtime. Any signature
    /// touching such a type has to return `PyResult`.
    pub fn needs_try(&self) -> bool {
        match self {
            Mapped::Prim(_)
            | Mapped::Str(_)
            | Mapped::Wrapper(_)
            | Mapped::EnumWrapper { .. } => false,
            Mapped::Seq(inner, len) => len.is_some() || inner.needs_try(),
            Mapped::Opt(inner) => inner.needs_try(),
            Mapped::Tup(parts) => parts.iter().any(Mapped::needs_try),
            Mapped::Path => false,
            Mapped::Ref(inner) => inner.needs_try(),
        }
    }

    /// Unwrap a Python-supplied value into its native Rust form.
    pub fn to_native(&self, expr: &str) -> String {
        match self {
            Mapped::Prim(_) => expr.into(),
            Mapped::Str(kind) => match kind {
                StrKind::Borrowed => format!("{expr}.as_str()"),
                StrKind::Owned | StrKind::Cow => expr.into(),
            },
            Mapped::Wrapper(_) => format!("{expr}.0"),
            Mapped::EnumWrapper { rust_path, .. } => format!("{rust_path}::from({expr})"),
            Mapped::Seq(inner, len) => {
                let elems = match &**inner {
                    // Python hands over owned strings; a `&str` element needs
                    // a `Vec<&str>` borrowed from them.
                    Mapped::Str(StrKind::Borrowed) => {
                        format!("{expr}.iter().map(String::as_str).collect::<Vec<_>>()")
                    }
                    Mapped::Prim(_) | Mapped::Str(_) => expr.to_string(),
                    _ if inner.needs_try() => format!(
                        "{expr}.into_iter().map(|v| Ok({})).collect::<PyResult<Vec<_>>>()?",
                        inner.to_native("v")
                    ),
                    _ => format!(
                        "{expr}.into_iter().map(|v| {}).collect::<Vec<_>>()",
                        inner.to_native("v")
                    ),
                };
                match len {
                    None => elems,
                    Some(n) => format!("__seq_to_array::<_, {n}>({elems})?"),
                }
            }
            Mapped::Opt(inner) => match **inner {
                Mapped::Prim(_) => expr.into(),
                // `.map(|v| v.as_str())` would return a borrow of the
                // closure's own argument.
                Mapped::Str(StrKind::Borrowed) => format!("{expr}.as_deref()"),
                // A fallible conversion's `?` cannot sit in a plain closure.
                _ if inner.needs_try() => format!(
                    "{expr}.map(|v| -> PyResult<_> {{ Ok({}) }}).transpose()?",
                    inner.to_native("v")
                ),
                _ => format!("{expr}.map(|v| {})", inner.to_native("v")),
            },
            Mapped::Tup(parts) if parts.is_empty() => expr.into(),
            Mapped::Tup(parts) => {
                let fields = parts
                    .iter()
                    .enumerate()
                    .map(|(i, p)| p.to_native(&format!("{expr}.{i}")))
                    .collect::<Vec<_>>();
                format!("({})", fields.join(", "))
            }
            Mapped::Path => expr.into(),
            Mapped::Ref(inner) => match &**inner {
                Mapped::Wrapper(_) => format!("&{expr}.0"),
                Mapped::Str(_) => inner.to_native(expr),
                other => format!("&{}", other.to_native(expr)),
            },
        }
    }

    /// The Python type annotation for `.pyi` stubs, for a value Python
    /// receives (a return or a field read). PyO3 converts `Vec<u8>` and
    /// `[u8; N]` to `bytes`, not a list.
    pub fn py_type(&self) -> String {
        self.annotation(false)
    }

    /// The annotation for a value Python passes in (a parameter): a byte
    /// sequence is taken from `bytes` or a list of ints alike.
    pub fn py_param_type(&self) -> String {
        self.annotation(true)
    }

    fn annotation(&self, param: bool) -> String {
        match self {
            Mapped::Seq(inner, _) if matches!(&**inner, Mapped::Prim(p) if p == "u8") => {
                if param { "bytes | list[int]".into() } else { "bytes".into() }
            }
            Mapped::Prim(p) => match p.as_str() {
                "bool" => "bool".into(),
                "f32" | "f64" => "float".into(),
                // PyO3 converts a `char` to and from a one-character `str`.
                "char" => "str".into(),
                _ => "int".into(),
            },
            Mapped::Str(_) => "str".into(),
            Mapped::Wrapper(w) => w.trim_start_matches("Py").to_string(),
            Mapped::EnumWrapper { wrapper, .. } => wrapper.trim_start_matches("Py").to_string(),
            Mapped::Seq(inner, _) => format!("list[{}]", inner.annotation(param)),
            Mapped::Opt(inner) => format!("{} | None", inner.annotation(param)),
            Mapped::Tup(parts) if parts.is_empty() => "None".into(),
            Mapped::Tup(parts) => format!(
                "tuple[{}]",
                parts.iter().map(|part| part.annotation(param)).collect::<Vec<_>>().join(", ")
            ),
            Mapped::Path => "str | os.PathLike".into(),
            Mapped::Ref(inner) => inner.annotation(param),
        }
    }
}

/// Scalars PyO3 converts without help.
const PRIMS: &[&str] = &[
    "bool", "f32", "f64", "i8", "i16", "i32", "i64", "i128", "isize", "u8", "u16", "u32", "u64",
    "u128", "usize", "char",
];

/// Rust operator traits mapped to their Python dunder equivalents and the
/// Rust operator symbol the generated dunder applies.
const OPS: &[(&str, &str, &str)] = &[
    ("Add", "__add__", "+"),
    ("Sub", "__sub__", "-"),
    ("Mul", "__mul__", "*"),
    ("Div", "__truediv__", "/"),
    ("Neg", "__neg__", "-"),
];

/// What [`Emitter::emit_functions`] produces.
#[derive(Default)]
struct EmittedFunctions {
    /// The wrappers' Rust source.
    rs: String,
    /// The stubs, by Python module (`""` for the top).
    pyi: BTreeMap<String, String>,
    /// Each function emitted, in emission order.
    list: Vec<EmittedFunction>,
    /// Each function emitted, as (Python path, Rust path), for COVERAGE.md.
    located: Vec<(String, String)>,
    /// Each function skipped, with its reason.
    skips: Vec<(String, String)>,
}

/// Everything one run generates.
#[derive(Debug)]
pub struct Output {
    /// `src/generated.rs`.
    pub rs: String,
    /// The extension's own stubs, `python/blam_tags/__init__.pyi`.
    pub pyi: String,
    /// `COVERAGE.md`.
    pub coverage: String,
    /// Each submodule's stubs, by file path under the package
    /// (`math/__init__.pyi`, `math/real_math.pyi`).
    pub stubs: BTreeMap<String, String>,
}

/// The emitter: owns the target registry and produces all three outputs.
pub struct Emitter<'a> {
    krate: &'a Crate,
    policy: &'a Policy,
    /// Rust type name → target, for resolving references between wrappers.
    /// A monomorphized type is keyed by its Python name.
    registry: HashMap<String, Target>,
    /// A monomorphized type's alias (a Rust type alias such as
    /// `AngleBounds`) → its registry key, so a signature spelled with the
    /// alias resolves too. Kept apart from the registry, which lists each
    /// class once.
    aliases: HashMap<String, String>,
    /// Items reached but deliberately or unavoidably not generated.
    pub skipped: Vec<(String, String)>,
    /// Wrapper name → (is `Copy`, is `Clone`) for the type it wraps. Reading a
    /// field out of `&self` has to copy or clone it; a type that is neither
    /// cannot be exposed as a property at all.
    wrapper_flags: HashMap<String, (bool, bool)>,
    /// `(crate, feature)` → the blam-tags-py feature that turns it on; see
    /// [`FeatureMap`].
    features: FeatureMap,
    /// Item id → the public module paths it can be named from; see
    /// [`Crate::public_locations`].
    locations: HashMap<String, Vec<String>>,
}

/// The engine features an item can sit behind (`(crate, feature)`, the crate
/// as rustdoc names it), each mapped to the blam-tags-py feature that enables
/// it, so the generated code can be gated on the wheel's own feature.
pub type FeatureMap = HashMap<(String, String), String>;

/// One emitted free function: where it is registered, and under what.
struct EmittedFunction {
    /// The Python module it goes in, as a `::` path under the extension
    /// (`math::real_math`); empty for the top of `blam_tags`.
    module: String,
    /// The Rust name of its generated wrapper.
    ident: String,
    /// Its `cfg` predicate, if it is gated.
    cfg: Option<String>,
}

impl<'a> Emitter<'a> {
    /// [`Self::with_features`] with no feature map (tests only).
    #[cfg(test)]
    pub fn new(krate: &'a Crate, policy: &'a Policy) -> Result<Self, String> {
        Self::with_features(krate, policy, FeatureMap::new())
    }

    /// Build a registry of every type the policy selects for generation;
    /// `features` is the map that gates feature-dependent items.
    ///
    /// The registry and the policy's `[types.X]` rules are keyed by the bare
    /// type name, so two types of one name would collide: the later one would
    /// replace the earlier in the registry, and one rule would apply to both.
    /// Either is refused here, naming both types, rather than resolved by
    /// iteration order.
    pub fn with_features(krate: &'a Crate, policy: &'a Policy, features: FeatureMap) -> Result<Self, String> {
        let mut registry: HashMap<String, Target> = HashMap::new();
        let mut aliases = HashMap::new();
        let mut skipped = Vec::new();
        // Each `[types.X]` rule's name → the first public type it matched.
        let mut ruled: HashMap<&str, String> = HashMap::new();

        for id in krate.ids_of_kind("struct").chain(krate.ids_of_kind("enum")) {
            let Some(item) = krate.item(id) else { continue };
            let Some(name) = Crate::name(item) else { continue };
            if !Crate::is_public(item) {
                continue;
            }
            let module = krate.module_path(id).unwrap_or_else(|| "?".to_owned());
            if policy.rule(name).is_some() {
                let here = qualified_path(krate, &policy.options.krate, id);
                if let Some(first) = ruled.insert(name, here.clone())
                    && first != here
                {
                    return Err(bare_name_collision(&format!("the `[types.{name}]` rule"), &first, &here));
                }
            }

            match policy.strategy_for(&module, name) {
                Strategy::Skip => {
                    skipped.push((
                        format!("{module}::{name}"),
                        policy.reason_for(&module, name),
                    ));
                    continue;
                }
                Strategy::Manual => {
                    skipped.push((
                        format!("{module}::{name}"),
                        format!("hand-written: {}", policy.reason_for(&module, name)),
                    ));
                }
                Strategy::Auto => {}
            }

            let rust_path = qualified_path(krate, &policy.options.krate, id);

            // A type behind a crate feature is compiled under the wheel's
            // matching feature; one whose fields differ by feature has no
            // single constructor to generate.
            let cfg = match cfg_predicate(krate, &features, id) {
                Ok(cfg) => cfg,
                Err(why) => {
                    skipped.push((format!("{module}::{name}"), why));
                    continue;
                }
            };
            if has_gated_fields(krate, item) {
                skipped.push((format!("{module}::{name}"), "a field sits behind a `cfg`, so the type has no single form to generate".into()));
                continue;
            }

            let docs = Crate::docs(item).unwrap_or("").to_string();
            let rule = policy.rule(name);
            let is_manual = policy.strategy_for(&module, name) == Strategy::Manual;

            // A data-carrying enum has no single mechanical Python form —
            // it could be a class hierarchy, a tagged dict, or a native
            // value, and only a human can pick. Fieldless enums do have
            // one: a Python enum.
            let is_enum = Crate::kind(item) == Some("enum");
            if is_enum && !enum_is_fieldless(krate, item) && !is_manual {
                skipped.push((
                    format!("{module}::{name}"),
                    "data-carrying enum — needs an explicit policy decision".into(),
                ));
                continue;
            }

            if type_borrows(item) && !is_manual {
                skipped.push((
                    format!("{module}::{name}"),
                    "borrows (takes a lifetime parameter), and a Python class must own its value".into(),
                ));
                continue;
            }

            // A generic type has no single ABI — emit one class per
            // policy-declared instantiation instead of one for the type.
            let monos = rule.map(|r| r.monomorphize.as_slice()).unwrap_or(&[]);
            if monos.is_empty() {
                if type_is_generic(item) {
                    skipped.push((
                        format!("{module}::{name}"),
                        "generic type with no `monomorphize` entries in policy".into(),
                    ));
                    continue;
                }
                let py_name = rule
                    .and_then(|r| r.python_name.clone())
                    .unwrap_or_else(|| name.to_string());
                if let Some(other) = registry.get(name) {
                    return Err(bare_name_collision("the generated-type registry", &other.rust_path, &rust_path));
                }
                registry.insert(
                    name.to_string(),
                    Target {
                        rust_path,
                        wrapper: format!("Py{py_name}"),
                        py_name,
                        aliases: Vec::new(),
                        generic_args: Vec::new(),
                        generic_map: BTreeMap::new(),
                        id: id.clone(),
                        docs,
                        is_enum,
                        is_manual,
                        cfg,
                    },
                );
            } else {
                let param_names = type_param_names(item);
                for mono in monos {
                    let generic_map: BTreeMap<String, String> = param_names
                        .iter()
                        .cloned()
                        .zip(mono.args.iter().cloned())
                        .collect();
                    for alias in &mono.aliases {
                        if let Some(other) = aliases.insert(alias.clone(), mono.name.clone()) {
                            return Err(format!(
                                "the alias `{alias}` is declared for both `{other}` and `{}`",
                                mono.name
                            ));
                        }
                    }
                    if let Some(other) = registry.get(&mono.name) {
                        return Err(bare_name_collision(
                            "the generated-type registry",
                            &other.rust_path,
                            &format!("{rust_path} as {}", mono.name),
                        ));
                    }
                    registry.insert(
                        // Keyed by Python name so each instantiation is
                        // independently addressable from the registry.
                        mono.name.clone(),
                        Target {
                            rust_path: rust_path.clone(),
                            wrapper: format!("Py{}", mono.name),
                            py_name: mono.name.clone(),
                            aliases: mono.aliases.clone(),
                            generic_args: mono.args.clone(),
                            generic_map,
                            id: id.clone(),
                            docs: docs.clone(),
                            is_enum,
                            is_manual,
                            cfg: cfg.clone(),
                        },
                    );
                }
            }
        }

        // Free functions are emitted only from `auto` modules. Record the
        // rest here so a function the policy excludes shows up in the
        // coverage report instead of vanishing.
        for id in krate.ids_of_kind("function") {
            let Some(item) = krate.item(id) else { continue };
            let Some(name) = Crate::name(item) else { continue };
            if !Crate::is_public(item) {
                continue;
            }
            let module = krate.module_path(id).unwrap_or_else(|| "?".to_owned());
            if policy.strategy_for(&module, name) != Strategy::Auto {
                skipped.push((
                    format!("{module}::{name}()"),
                    policy.reason_for(&module, name),
                ));
            }
        }

        let impls = krate.impls_by_type();
        let wrapper_flags = registry
            .values()
            .map(|t| {
                let traits = trait_set(&impls, t);
                (t.wrapper.clone(), (traits.contains("Copy"), traits.contains("Clone")))
            })
            .collect();

        Ok(Self {
            krate,
            policy,
            registry,
            aliases,
            skipped,
            wrapper_flags,
            features,
            locations: krate.public_locations(),
        })
    }

    /// How a field of this type must be read out of `&self`.
    ///
    /// `Copy` fields can be read directly; anything else has to be cloned,
    /// and a type that is neither `Copy` nor `Clone` cannot be exposed as a
    /// property at all.
    ///
    /// That holds at any depth: an `Option<W>`, `Vec<W>` or tuple holding a
    /// wrapper that cannot be cloned is skipped too, rather than emitting a
    /// `.clone()` that does not compile.
    fn field_access(&self, mapped: &Mapped, access: &str) -> Option<String> {
        match mapped {
            // Scalars are `Copy`; borrowed strings and fixed arrays copy as part
            // of their own conversion. An owned `String` moves out, so the field
            // is cloned here: the one copy a getter needs.
            Mapped::Str(StrKind::Owned) => Some(format!("{access}.clone()")),
            Mapped::Prim(_) | Mapped::Str(_) => Some(access.to_string()),
            // A fixed array reads out by copy only when what it holds is `Copy`.
            Mapped::Seq(_, Some(_)) if mapped.wrappers().iter().all(|w| self.wrapper_copy(w)) => {
                Some(access.to_string())
            }
            Mapped::Seq(_, Some(_)) => self.wrappers_clonable(mapped).then(|| format!("{access}.clone()")),
            Mapped::Wrapper(w) | Mapped::EnumWrapper { wrapper: w, .. } => {
                match self.wrapper_flags.get(w) {
                    Some((true, _)) => Some(access.to_string()),
                    Some((_, true)) => Some(format!("{access}.clone()")),
                    _ => None,
                }
            }
            _ => self.wrappers_clonable(mapped).then(|| format!("{access}.clone()")),
        }
    }

    /// The wrapped type is `Copy`.
    fn wrapper_copy(&self, wrapper: &str) -> bool {
        self.wrapper_flags.get(wrapper).is_some_and(|(copy, _)| *copy)
    }

    /// Every wrapper `mapped` holds, at any depth, can be cloned (and so has
    /// the `FromPyObject` a by-value parameter or setter needs).
    fn wrappers_clonable(&self, mapped: &Mapped) -> bool {
        mapped
            .wrappers()
            .iter()
            .all(|w| self.wrapper_flags.get(*w).is_some_and(|(copy, clone)| *copy || *clone))
    }

    /// Python can hand this parameter over: a wrapper borrowed at the top
    /// crosses as `&PyW`, and anything else is extracted by value, which a
    /// wrapper that cannot be cloned does not support at any depth.
    fn param_passable(&self, mapped: &Mapped) -> bool {
        match mapped {
            Mapped::Ref(inner) if matches!(**inner, Mapped::Wrapper(_)) => true,
            other => self.wrappers_clonable(other),
        }
    }

    /// A return type in the form a `#[pymethods]` function can hand back,
    /// and whether the call's result must be cloned out of a borrow first.
    ///
    /// A borrowed scalar or wrapper (`&T`) is cloned out, which needs `T`
    /// to be `Copy` or `Clone`. A borrow anywhere deeper (`Option<&T>`, a
    /// tuple holding one) has no owned form here, so the member is reported
    /// as skipped rather than emitted as code that does not compile.
    fn returnable(&self, mapped: Mapped) -> Result<(Mapped, bool), String> {
        // A hand-written wrapper keeps state of its own beside the value
        // (`TagFile`'s edit log), so the generated code cannot build one.
        if let Some(manual) = mapped
            .wrappers()
            .into_iter()
            .find(|w| self.registry.values().any(|t| t.is_manual && t.wrapper == *w))
        {
            return Err(format!(
                "returns the hand-written `{}`, which generated code cannot construct",
                manual.trim_start_matches("Py")
            ));
        }
        if let Mapped::Ref(inner) = &mapped {
            match &**inner {
                Mapped::Prim(_) => return Ok(((**inner).clone(), true)),
                Mapped::Wrapper(w) | Mapped::EnumWrapper { wrapper: w, .. } => {
                    return if self.wrapper_flags.get(w).is_some_and(|(copy, clone)| *copy || *clone) {
                        Ok(((**inner).clone(), true))
                    } else {
                        Err(format!(
                            "returns a borrowed `{}`, which is neither Copy nor Clone",
                            w.trim_start_matches("Py")
                        ))
                    };
                }
                // `&[T]` is copied out element by element (`wrap_native`).
                Mapped::Seq(element, _) if !element.holds_ref() => return Ok((mapped, false)),
                _ => {}
            }
        }
        if mapped.holds_ref() {
            return Err("return type holds a borrow, which has no owned Python form".into());
        }
        Ok((mapped, false))
    }

    /// Rustdoc text made fit for a generated Rust doc comment. Intra-doc
    /// links are written for the engine, where `crate::` is `blam_tags`; in
    /// the generated crate it means `blam_tags_py`, so the link brackets are
    /// dropped (the code span stays) and `crate::` is spelled out.
    fn rust_doc(&self, docs: &str) -> String {
        strip_intra_doc_links(docs).replace("crate::", &format!("{}::", self.policy.options.krate))
    }

    /// Rustdoc text for a `.pyi` docstring: as [`Self::rust_doc`].
    fn py_doc(&self, docs: &str) -> String {
        self.rust_doc(docs)
    }

    /// The first paragraph of `docs`, on one line, for a stub docstring;
    /// `None` when there is no doc.
    fn py_summary(&self, docs: &str) -> Option<String> {
        doc_summary(&self.py_doc(docs))
    }

    /// Map a rustdoc type description onto its Python-facing form.
    /// `self_ty` resolves `Self` inside an impl block.
    fn map_type(&self, ty: &Value, self_ty: &Target) -> Option<Mapped> {
        self.map_type_in(ty, self_ty, &BTreeMap::new())
    }

    /// As [`Self::map_type`], but with `locals` supplying resolutions for a
    /// method's own type parameters (`P: AsRef<Path>` → a path).
    fn map_type_in(
        &self,
        ty: &Value,
        self_ty: &Target,
        locals: &BTreeMap<String, Mapped>,
    ) -> Option<Mapped> {
        if let Some(p) = ty.get("primitive").and_then(Value::as_str) {
            // rustdoc classifies `str` as a primitive, not as a resolved path
            // to `String` — so it needs handling here or every `&str`
            // parameter silently drops its method.
            if p == "str" {
                return Some(Mapped::Str(StrKind::Borrowed));
            }
            return PRIMS.contains(&p).then(|| Mapped::Prim(p.to_string()));
        }
        if let Some(g) = ty.get("generic").and_then(Value::as_str) {
            if g == "Self" {
                return Some(self_ty.as_mapped());
            }
            if let Some(m) = locals.get(g) {
                return Some(m.clone());
            }
            // A type parameter of a monomorphized type resolves through the
            // instantiation the policy declared.
            let concrete = self_ty.generic_map.get(g)?;
            if PRIMS.contains(&concrete.as_str()) {
                return Some(Mapped::Prim(concrete.clone()));
            }
            return self.registry.get(concrete).map(Target::as_mapped);
        }
        if let Some(r) = ty.get("borrowed_ref") {
            // `&str` / `&mut T` both reduce to their pointee here; the
            // wrapper owns its data, so borrows never escape.
            return match self.map_type_in(r.get("type")?, self_ty, locals)? {
                Mapped::Str(_) => Some(Mapped::Str(StrKind::Borrowed)),
                other => Some(Mapped::Ref(Box::new(other))),
            };
        }
        if let Some(a) = ty.get("array") {
            let inner = self.map_type_in(a.get("type")?, self_ty, locals)?;
            // rustdoc stores the length as a string expression; only a plain
            // integer literal can be turned into a checked conversion.
            let len = a.get("len")?.as_str()?.parse::<usize>().ok()?;
            return Some(Mapped::Seq(Box::new(inner), Some(len)));
        }
        if let Some(s) = ty.get("slice") {
            let inner = self.map_type_in(s, self_ty, locals)?;
            return Some(Mapped::Seq(Box::new(inner), None));
        }
        if let Some(parts) = ty.get("tuple").and_then(Value::as_array) {
            let mapped: Option<Vec<_>> =
                parts.iter().map(|p| self.map_type_in(p, self_ty, locals)).collect();
            return Some(Mapped::Tup(mapped?));
        }
        if let Some(rp) = ty.get("resolved_path") {
            let path = rp.get("path")?.as_str()?;
            let last = path.rsplit("::").next()?;
            match last {
                "String" => return Some(Mapped::Str(StrKind::Owned)),
                "str" => return Some(Mapped::Str(StrKind::Borrowed)),
                "Cow" => return Some(Mapped::Str(StrKind::Cow)),
                "Option" | "Vec" => {
                    let arg = first_type_arg(rp)?;
                    let inner = self.map_type_in(&arg, self_ty, locals)?;
                    return Some(if last == "Option" {
                        Mapped::Opt(Box::new(inner))
                    } else {
                        Mapped::Seq(Box::new(inner), None)
                    });
                }
                _ => {}
            }
            // A reference to another generated wrapper: by its name, by a
            // monomorphized type's alias (`AngleBounds`), or, for a generic
            // written out (`Bounds<f32>`), by the instantiation whose
            // arguments match. Monomorphized types are registered under
            // their Python names, so the plain name alone misses them.
            if let Some(t) = self.registry.get(last) {
                return Some(t.as_mapped());
            }
            if let Some(t) = self.aliases.get(last).and_then(|key| self.registry.get(key)) {
                return Some(t.as_mapped());
            }
            let args = type_arg_names(rp);
            if !args.is_empty() {
                let suffix = format!("::{last}");
                return self
                    .registry
                    .values()
                    .find(|t| t.rust_path.ends_with(&suffix) && t.generic_args == args)
                    .map(Target::as_mapped);
            }
            return None;
        }
        None
    }

    /// The Python exception a `Result`'s error half maps to.
    ///
    /// `std::io::Error` has an exact Python counterpart, so it uses the
    /// builtin. A named crate error becomes a generated exception of the same
    /// name, which lets callers catch precisely what `blam-tags` raises.
    /// Anything else — notably `Box<dyn Error>` — falls back to one catch-all
    /// so no error is silently widened into a bare `Exception`.
    ///
    /// Returns the exception's Rust path and, for a generated class, its name.
    /// The caller records the name only once the member using it is emitted,
    /// so a member skipped later (its return type has no mapping, say) does
    /// not leave a class in the coverage report that no generated code uses.
    fn exception_for(err: &Value) -> (String, Option<String>) {
        if let Some(path) = err
            .get("resolved_path")
            .and_then(|r| r.get("path"))
            .and_then(Value::as_str)
        {
            let last = path.rsplit("::").next().unwrap_or(path);
            // By path segment: a substring test would send `animation::Error`
            // or `collision_import::Error` to `OSError` too.
            if path.starts_with("std::io") || last == "Error" && path.split("::").any(|segment| segment == "io") {
                return ("pyo3::exceptions::PyOSError".into(), None);
            }
            // `Box<dyn Error>` and friends are containers, not error types —
            // naming the exception after the container would produce a
            // Python class called `Box`.
            let is_container = matches!(last, "Box" | "Rc" | "Arc" | "Cow");
            if !is_container && last != "Error" && !last.is_empty() {
                return (format!("crate::errors::{last}"), Some(last.to_string()));
            }
        }
        ("crate::errors::BlamTagsError".into(), Some("BlamTagsError".to_string()))
    }

    /// Generate the wrapper source, the stubs, and the coverage report.
    ///
    /// Fails if two free functions would take one Python name in one module.
    pub fn run(&mut self) -> Result<Output, String> {
        let impls = self.krate.impls_by_type();
        let mut targets: Vec<&Target> = self.registry.values().collect();
        targets.sort_by(|a, b| a.py_name.cmp(&b.py_name));

        let mut rs = String::new();
        let mut pyi = String::new();
        let mut unmapped: Vec<(String, String)> = Vec::new();
        let mut exceptions = BTreeSet::new();

        header(&mut rs, &mut pyi, &self.policy.options.python_module);
        // Emitted ahead of the classes so the stub can import the submodules
        // at its top; the source still lists the classes first.
        let functions = self.emit_functions(&mut exceptions)?;
        let tree = ModuleTree::new(functions.list.iter().map(|f| f.module.clone()));
        let top_children = tree.children("");
        if !top_children.is_empty() {
            for child in &top_children {
                let _ = writeln!(pyi, "from . import {child} as {child}");
            }
            let _ = writeln!(pyi);
        }

        for target in &targets {
            if target.is_manual {
                continue;
            }
            let (code, stub, skips) = self.emit_type(target, &impls, &mut exceptions);
            match &target.cfg {
                Some(cfg) => rs.push_str(&gated_module(cfg, &target.wrapper.to_lowercase(), &code)),
                None => rs.push_str(&code),
            }
            pyi.push_str(&stub);
            unmapped.extend(skips);
        }

        rs.push_str(&functions.rs);
        unmapped.extend(functions.skips);

        // The submodules' stubs.
        let class_names: Vec<&str> = targets.iter().flat_map(|t| std::iter::once(t.py_name.as_str()).chain(t.aliases.iter().map(String::as_str))).collect();
        let mut stubs = BTreeMap::new();
        for module in tree.modules() {
            let stub = submodule_stub(
                &self.policy.options.python_module,
                module,
                &tree.children(module),
                functions.pyi.get(module).map(String::as_str).unwrap_or(""),
                &class_names,
            );
            stubs.insert(tree.stub_file(module), stub);
        }
        pyi.push_str(functions.pyi.get("").map(String::as_str).unwrap_or(""));

        // Every hand-written wrapper the policy promises must exist, whether
        // or not a generated signature happens to name it.
        for target in &targets {
            if target.is_manual {
                let _ = writeln!(
                    rs,
                    "const _: fn() = || {{ let _ = std::mem::size_of::<{}>(); }};",
                    target.wrapper
                );
            }
        }
        let _ = writeln!(rs);

        // Module registration.
        let _ = writeln!(rs, "/// Register every generated class on the extension module, and every");
        let _ = writeln!(rs, "/// generated function on the module (or submodule) its Rust path names.");
        let _ = writeln!(
            rs,
            "pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {{"
        );
        for target in &targets {
            if target.is_manual {
                continue;
            }
            if let Some(cfg) = &target.cfg {
                let _ = writeln!(rs, "    #[cfg({cfg})]");
            }
            let _ = writeln!(rs, "    m.add_class::<{}>()?;", target.wrapper);
        }
        for f in functions.list.iter().filter(|f| f.module.is_empty()) {
            if let Some(cfg) = &f.cfg {
                let _ = writeln!(rs, "    #[cfg({cfg})]");
            }
            let _ = writeln!(rs, "    m.add_function(pyo3::wrap_pyfunction!({}, m)?)?;", f.ident);
        }
        for target in &targets {
            for alias in &target.aliases {
                let _ = writeln!(
                    rs,
                    "    m.add(\"{alias}\", m.getattr(\"{}\")?)?;",
                    target.py_name
                );
            }
        }
        for child in &top_children {
            register_submodule(&mut rs, &self.policy.options.python_module, &tree, &functions.list, child, 1, None);
        }
        let _ = writeln!(rs, "    Ok(())\n}}");

        for target in &targets {
            for alias in &target.aliases {
                let _ = writeln!(pyi, "\n{alias} = {}", target.py_name);
            }
        }

        let mut coverage = self.coverage(&targets, &unmapped);
        let _ = writeln!(coverage, "\n## Generated functions ({})\n", functions.located.len());
        for (python, rust) in &functions.located {
            let _ = writeln!(coverage, "- `{python}` ← `{rust}`");
        }
        let _ = writeln!(
            coverage,
            "\n## Exceptions required from `src/errors.rs` ({})\n",
            exceptions.len()
        );
        for exc in &exceptions {
            let _ = writeln!(coverage, "- `{exc}`");
        }
        Ok(Output { rs, pyi, coverage, stubs })
    }

    /// The Python module a free function goes in: the one that mirrors its
    /// shortest public Rust path (`math::real_math` for
    /// `blam_tags::math::real_math::dot`), or the top of the extension for
    /// one re-exported at a crate root (`blam_tags::parse_group_tag`). Ties
    /// go to the first path in order. An item with no public path (it is
    /// public, but only in a private module) keeps its defining module.
    fn python_module(&self, id: &str, defining: &str) -> String {
        let depth = |path: &String| if path.is_empty() { 0 } else { path.split("::").count() };
        self.locations
            .get(id)
            .and_then(|paths| paths.iter().min_by(|a, b| depth(a).cmp(&depth(b)).then_with(|| a.cmp(b))))
            .cloned()
            .unwrap_or_else(|| defining.to_owned())
    }

    /// Emit the crate's module-level free functions as `#[pyfunction]`s.
    ///
    /// These live in `paths` rather than in any impl block, so they are
    /// collected separately from methods. `Self` cannot appear in one, so
    /// type resolution runs against a placeholder target. The generated
    /// exception classes the emitted functions raise are added to `exceptions`.
    ///
    /// Each goes in the Python module [`Emitter::python_module`] picks, and
    /// its Rust wrapper is named for that module (`math_real_math_dot`) so
    /// that functions of one name in two modules (Halo 2's and Halo 3's
    /// `periodic_function_evaluate`) both bind. Two of one name in the same
    /// Python module are refused, naming both.
    fn emit_functions(
        &self,
        exceptions: &mut BTreeSet<String>,
    ) -> Result<EmittedFunctions, String> {
        let mut out = EmittedFunctions::default();
        let mut emitted: HashMap<(String, String), String> = HashMap::new();
        let mut idents: HashMap<String, String> = HashMap::new();

        let mut ids: Vec<&String> = self.krate.ids_of_kind("function").collect();
        ids.sort();

        for id in ids {
            let Some(item) = self.krate.item(id) else { continue };
            let Some(name) = Crate::name(item) else { continue };
            if !Crate::is_public(item) {
                continue;
            }
            let module = self.krate.module_path(id).unwrap_or_else(|| "?".to_owned());
            if self.policy.strategy_for(&module, name) != Strategy::Auto {
                continue;
            }
            let rust_path = self.qualified_path(id);
            let cfg = match cfg_predicate(self.krate, &self.features, id) {
                Ok(cfg) => cfg,
                Err(why) => {
                    out.skips.push((format!("{module}::{name}"), why));
                    continue;
                }
            };
            let python_module = self.python_module(id, &module);
            let py_name = sanitize_py_ident(name);
            let ident = if python_module.is_empty() {
                py_name.clone()
            } else {
                format!("{}_{py_name}", python_module.replace("::", "_"))
            };
            match self.emit_function(item, name, &ident, &rust_path) {
                Ok((code, stub, exception)) => {
                    if let Some(first) = emitted.insert((python_module.clone(), py_name.clone()), rust_path.clone()) {
                        let place = if python_module.is_empty() { "the top of the Python module".to_owned() } else { format!("the Python module `{}.{}`", self.policy.options.python_module, python_module.replace("::", ".")) };
                        return Err(bare_name_collision(&format!("{place}'s function namespace"), &first, &rust_path));
                    }
                    if let Some(first) = idents.insert(ident.clone(), rust_path.clone()) {
                        return Err(format!("`{first}` and `{rust_path}` would both be generated as `fn {ident}`"));
                    }
                    if let Some(cfg) = &cfg {
                        let _ = writeln!(out.rs, "#[cfg({cfg})]");
                    }
                    out.rs.push_str(&code);
                    out.pyi.entry(python_module.clone()).or_default().push_str(&stub);
                    let python = if python_module.is_empty() {
                        format!("{}.{py_name}", self.policy.options.python_module)
                    } else {
                        format!("{}.{}.{py_name}", self.policy.options.python_module, python_module.replace("::", "."))
                    };
                    out.located.push((python, rust_path));
                    out.list.push(EmittedFunction { module: python_module, ident, cfg });
                    exceptions.extend(exception);
                }
                Err(why) => out.skips.push((format!("{module}::{name}"), why)),
            }
        }
        out.located.sort();
        Ok(out)
    }

    /// The crate-qualified Rust path of a nameable item.
    fn qualified_path(&self, id: &str) -> String {
        qualified_path(self.krate, &self.policy.options.krate, id)
    }

    /// Lower a function's parameters (`inputs`, the receiver already left out)
    /// and its return type `raw_out` to their Python-facing forms, or explain
    /// why the function cannot be bound. Shared by free functions and methods,
    /// which differ only in what `Self` resolves against and how the call is
    /// spelled.
    fn lower_signature<'v>(
        &self,
        inputs: impl Iterator<Item = &'v Value>,
        raw_out: &Value,
        target: &Target,
        locals: &BTreeMap<String, Mapped>,
    ) -> Result<Lowered, String> {
        let mut args = Vec::new();
        let mut call = Vec::new();
        let mut stub_args = Vec::new();
        // A fixed-size-array parameter makes the whole call fallible: the
        // length check happens at the boundary, not in `blam-tags`.
        let mut args_fallible = false;
        for (position, input) in inputs.enumerate() {
            let raw_name = input[0].as_str().ok_or("unnamed arg")?;
            // A parameter written as a pattern (`[x, y, z]: [f32; 3]`, or
            // `_`) has no name to bind in the wrapper; it gets a positional one.
            let aname = if is_plain_ident(raw_name) {
                // A Rust param name may be a Python keyword (e.g. `from`), which is a
                // valid Rust identifier but breaks the `.pyi` and makes pyo3 expose an
                // uncallable kwarg. Rename it consistently on the Python-facing side.
                sanitize_py_ident(raw_name)
            } else {
                format!("arg{position}")
            };
            // The wrapper hands the callee a borrow of a value converted from
            // Python for this call, so a change through `&mut` would land on
            // a copy Python never sees (and `&` would not compile).
            if input[1].get("borrowed_ref").and_then(|r| r.get("is_mutable")).and_then(Value::as_bool) == Some(true) {
                return Err(format!("parameter `{raw_name}` is `&mut`: the change would land on a copy Python never sees"));
            }
            let mapped = self
                .map_type_in(&input[1], target, locals)
                .ok_or_else(|| format!("parameter `{raw_name}` has no Python mapping"))?;
            if !self.param_passable(&mapped) {
                return Err(format!("parameter `{raw_name}` holds a type that cannot be cloned, so Python cannot pass it"));
            }
            args_fallible |= mapped.needs_try();
            args.push(format!("{aname}: {}", mapped.param_sig()));
            call.push(mapped.param_to_native(&aname));
            stub_args.push(format!("{aname}: {}", mapped.py_param_type()));
        }

        // A `Result` return raises in Python: the error half selects an
        // exception type and never reaches the caller as a value.
        let mut exception_class = None;
        let (out_owned, exception) = match split_result(self.krate, raw_out) {
            Some((ok, err)) => {
                let (path, class) = Self::exception_for(&err);
                exception_class = class;
                (ok, Some(path))
            }
            None => (raw_out.clone(), None),
        };
        let (mapped_out, clone_out) = if out_owned.is_null() {
            (None, false)
        } else {
            let mapped = self
                .map_type_in(&out_owned, target, locals)
                .ok_or("return type has no Python mapping")?;
            let (mapped, clone) = self.returnable(mapped)?;
            (Some(mapped), clone)
        };
        let (ret_sig, ret_py) = match &mapped_out {
            None => ("()".to_string(), "None".to_string()),
            Some(m) => (m.rust_sig(), m.py_type()),
        };
        Ok(Lowered {
            args,
            call,
            stub_args,
            args_fallible,
            exception,
            exception_class,
            mapped_out,
            clone_out,
            ret_sig,
            ret_py,
        })
    }

    /// Emit one free function: its code, its stub, and the generated
    /// exception class it raises, if any.
    fn emit_function(
        &self,
        item: &Value,
        name: &str,
        ident: &str,
        rust_path: &str,
    ) -> Result<(String, String, Option<String>), String> {
        let func = &item["inner"]["function"];
        if let Some(why) = unbindable_header(func) {
            return Err(why.into());
        }
        let locals = generic_locals(func)?;
        let py_name = sanitize_py_ident(name);

        // `Self` cannot occur in a free function, so the placeholder target
        // it resolves against is never consulted.
        let placeholder = Target::default();

        let sig = &func["sig"];
        let inputs = sig["inputs"].as_array().ok_or("no inputs")?;
        let Lowered { args, call, stub_args, args_fallible, exception, exception_class, mapped_out, clone_out, ret_sig, ret_py } =
            self.lower_signature(inputs.iter(), &sig["output"], &placeholder, &locals)?;

        let inner_call = format!("{rust_path}({})", call.join(", "));
        let body = call_body(inner_call, exception.as_deref(), clone_out, mapped_out.as_ref());
        let fallible = exception.is_some() || args_fallible;

        let docs = Crate::docs(item).unwrap_or("");
        let mut rs = String::new();
        for line in self.rust_doc(docs).lines() {
            let _ = writeln!(rs, "/// {line}");
        }
        if ident == py_name {
            let _ = writeln!(rs, "#[pyfunction]");
        } else {
            let _ = writeln!(rs, "#[pyfunction(name = \"{py_name}\")]");
        }
        if fallible {
            let _ = writeln!(
                rs,
                "pub fn {ident}({}) -> PyResult<{ret_sig}> {{ Ok({body}) }}\n",
                args.join(", ")
            );
        } else {
            let _ = writeln!(
                rs,
                "pub fn {ident}({}) -> {ret_sig} {{ {body} }}\n",
                args.join(", ")
            );
        }
        let pyi = format!(
            "def {py_name}({}) -> {ret_py}:{}\n",
            stub_args.join(", "),
            stub_body(&self.py_doc(docs), "    ")
        );
        Ok((rs, pyi, exception_class))
    }

    /// Emit one wrapper class. The generated exception classes its methods
    /// raise are added to `exceptions`.
    fn emit_type(
        &self,
        target: &Target,
        impls: &HashMap<String, Vec<&Value>>,
        exceptions: &mut BTreeSet<String>,
    ) -> (String, String, Vec<(String, String)>) {
        let mut rs = String::new();
        let mut pyi = String::new();
        let mut skips = Vec::new();
        let item = self.krate.item(&target.id).expect("target id in index");
        let path = target.concrete_path();
        let expr_path = target.concrete_expr_path();
        let wrapper = &target.wrapper;

        let traits = trait_set(impls, target);
        // The wrapper can only derive what the wrapped type supports.
        // `TagFile`, for instance, is `Debug` and nothing else — so it cannot
        // be cloned, cannot implement `FromPyObject`, and can only ever be
        // passed to Rust by reference.
        let clonable = traits.contains("Clone") || target.is_enum;
        let derives = {
            let mut d = Vec::new();
            if clonable {
                d.push("Clone");
            }
            if traits.contains("Copy") {
                d.push("Copy");
            }
            if traits.contains("PartialEq") {
                d.push("PartialEq");
            }
            d
        };
        let mut class_opts = vec![
            format!("name = \"{}\"", target.py_name),
            format!("module = \"{}\"", self.policy.options.python_module),
        ];
        // Wrappers are passed by value as method parameters and pulled back
        // out by `extract` in the operator dispatchers, both of which need
        // `FromPyObject`. PyO3 0.29 deprecates deriving it implicitly from
        // `Clone`, so opt in explicitly — but only where `Clone` exists.
        if clonable {
            class_opts.push("from_py_object".into());
        }
        if traits.contains("PartialEq") {
            class_opts.push("eq".into());
        }

        for line in self.rust_doc(&target.docs).lines() {
            let _ = writeln!(rs, "/// {line}");
        }
        let variants = if target.is_enum { enum_variants(self.krate, item) } else { Vec::new() };
        if target.is_enum {
            // A fieldless enum mirrors as a PyO3 "simple enum": the variants
            // are redeclared rather than wrapped, so `From` in both
            // directions is what carries values across the boundary.
            // The mirror derives its own `PartialEq`, so it always compares;
            // and a class that defines `__eq__` without `__hash__` is
            // unhashable in Python, which would keep its members out of
            // dicts and sets as an `enum.Enum` (the stub's claim) is not.
            if !class_opts.iter().any(|opt| opt == "eq") {
                class_opts.push("eq".into());
            }
            let _ = writeln!(rs, "#[pyclass({}, eq_int, hash, frozen)]", class_opts.join(", "));
            let _ = writeln!(rs, "#[derive(Clone, Copy, PartialEq, Eq, Hash)]");
            let _ = writeln!(rs, "pub enum {wrapper} {{");
            for (v, docs) in &variants {
                for line in self.rust_doc(docs).lines() {
                    let _ = writeln!(rs, "    /// {line}");
                }
                // `None`, `True` and `False` are fine Rust variants but not
                // Python attribute names.
                let py_variant = sanitize_py_ident(v);
                if py_variant != *v {
                    let _ = writeln!(rs, "    #[pyo3(name = \"{py_variant}\")]");
                }
                let _ = writeln!(rs, "    {v},");
            }
            let _ = writeln!(rs, "}}\n");

            let _ = writeln!(rs, "impl From<{path}> for {wrapper} {{");
            let _ = writeln!(rs, "    fn from(v: {path}) -> Self {{");
            let _ = writeln!(rs, "        match v {{");
            for (v, _) in &variants {
                let _ = writeln!(rs, "            {expr_path}::{v} => Self::{v},");
            }
            let _ = writeln!(rs, "        }}\n    }}\n}}\n");

            let _ = writeln!(rs, "impl From<{wrapper}> for {path} {{");
            let _ = writeln!(rs, "    fn from(v: {wrapper}) -> Self {{");
            let _ = writeln!(rs, "        match v {{");
            for (v, _) in &variants {
                let _ = writeln!(rs, "            {wrapper}::{v} => Self::{v},");
            }
            let _ = writeln!(rs, "        }}\n    }}\n}}\n");
        } else {
            let _ = writeln!(rs, "#[pyclass({})]", class_opts.join(", "));
            if !derives.is_empty() {
                let _ = writeln!(rs, "#[derive({})]", derives.join(", "));
            }
            let _ = writeln!(rs, "pub struct {wrapper}(pub {path});\n");
        }
        let _ = writeln!(rs, "#[pymethods]");
        let _ = writeln!(rs, "impl {wrapper} {{");

        // A PyO3 simple enum is a plain class whose variants are class
        // attributes, not an `enum.Enum`: `isinstance(v, enum.Enum)` and
        // `X["V"]` fail at runtime, so the stub does not claim them.
        let _ = writeln!(pyi, "\nclass {}:", target.py_name);
        if !target.docs.trim().is_empty() {
            let doc = self.py_doc(&target.docs).replace('\n', " ");
            let _ = writeln!(pyi, "    {}", py_docstring(doc.trim()));
        }
        if target.is_enum {
            for (v, docs) in &variants {
                let _ = writeln!(pyi, "    {}: ClassVar[{}]", sanitize_py_ident(v), target.py_name);
                if let Some(doc) = self.py_summary(docs) {
                    let _ = writeln!(pyi, "    {}", py_docstring(&doc));
                }
            }
            let _ = writeln!(pyi, "    def __int__(self) -> int: ...");
        }

        // ---- fields → constructor + properties ----
        // Enum variants are declared above, not exposed as properties.
        let fields = if target.is_enum { Vec::new() } else { struct_fields(self.krate, item) };
        let mut ctor_args = Vec::new();
        let mut ctor_init = Vec::new();
        let is_tuple = fields.iter().all(|(n, _, _)| n.chars().all(char::is_numeric));
        // The Python names of the field properties, which no method may
        // reuse: the method would silently replace the property.
        let mut field_names = BTreeSet::new();
        // What `__getnewargs__` hands back: each constructor argument, read
        // the way its getter reads it.
        let mut newargs = Vec::new();

        // A struct with private fields cannot be built from its public ones,
        // so no constructor is derived — callers go through its associated
        // functions instead.
        let has_private_fields = struct_has_stripped_fields(item);
        let mut all_fields_exposed = true;

        for (fname, fty, fdocs) in &fields {
            let Some(mapped) = self.map_type(fty, target) else {
                skips.push((
                    format!("{}.{fname}", target.py_name),
                    "field type has no Python mapping".into(),
                ));
                all_fields_exposed = false;
                continue;
            };
            // Reading a field out of `&self` copies or clones it; a field
            // whose type does neither cannot become a property.
            let Some(access) = self.field_access(&mapped, &format!("self.0.{fname}")) else {
                skips.push((
                    format!("{}.{fname}", target.py_name),
                    "field type is neither Copy nor Clone, so it cannot be read \
                     out of a shared reference"
                        .into(),
                ));
                all_fields_exposed = false;
                continue;
            };
            // Tuple-struct fields are positional in Rust but need a name in
            // Python; a single-field newtype reads best as `.value`. A field
            // named for a Python keyword gets the parameter rename.
            let py_field = if is_tuple && fields.len() == 1 {
                "value".to_string()
            } else {
                sanitize_py_ident(fname)
            };
            let sig = mapped.rust_sig();
            let param_sig = mapped.param_sig();
            field_names.insert(py_field.clone());

            for line in self.rust_doc(fdocs).lines() {
                let _ = writeln!(rs, "    /// {line}");
            }
            let _ = writeln!(rs, "    #[getter({py_field})]");
            let _ = writeln!(
                rs,
                "    fn get_{py_field}(&self) -> {sig} {{ {} }}",
                mapped.wrap_native(&access)
            );

            // A setter needs to accept the value from Python, which requires
            // `FromPyObject` — and for a wrapper that means `Clone`.
            let settable = match &mapped {
                Mapped::Wrapper(w) | Mapped::EnumWrapper { wrapper: w, .. } => {
                    self.wrapper_flags.get(w).map(|(_, c)| *c).unwrap_or(false)
                }
                other => self.wrappers_clonable(other),
            };
            if settable {
                let _ = writeln!(rs, "    #[setter({py_field})]");
                if mapped.needs_try() {
                    let _ = writeln!(
                        rs,
                        "    fn set_{py_field}(&mut self, value: {param_sig}) -> PyResult<()> \
                         {{ self.0.{fname} = {}; Ok(()) }}",
                        mapped.param_to_native("value")
                    );
                } else {
                    let _ = writeln!(
                        rs,
                        "    fn set_{py_field}(&mut self, value: {param_sig}) {{ self.0.{fname} = {}; }}",
                        mapped.param_to_native("value")
                    );
                }
                ctor_args.push(format!("{py_field}: {param_sig}"));
                ctor_init.push((fname.clone(), mapped.param_to_native(&py_field)));
                newargs.push((sig.clone(), mapped.wrap_native(&access)));
            } else {
                all_fields_exposed = false;
            }
            let summary = self.py_summary(fdocs);
            if settable {
                let _ = writeln!(pyi, "    {py_field}: {}", mapped.py_type());
                if let Some(doc) = &summary {
                    let _ = writeln!(pyi, "    {}", py_docstring(doc));
                }
            } else {
                // No setter, so the stub must not claim the attribute is
                // assignable.
                let _ = writeln!(pyi, "    @property");
                let _ = writeln!(
                    pyi,
                    "    def {py_field}(self) -> {}:{}",
                    mapped.py_type(),
                    stub_body(&self.py_doc(fdocs), "        ")
                );
            }
        }

        if has_private_fields || !all_fields_exposed {
            if !fields.is_empty() {
                skips.push((
                    format!("{}.__init__", target.py_name),
                    "struct has fields that cannot be set from Python, so no \
                     constructor is derived"
                        .into(),
                ));
            }
            ctor_args.clear();
        }

        if !ctor_args.is_empty() {
            let ctor_fallible = fields
                .iter()
                .filter_map(|(_, t, _)| self.map_type(t, target))
                .any(|m| m.needs_try());
            let _ = writeln!(rs, "    #[new]");
            let body = if is_tuple {
                format!(
                    "{expr_path}({})",
                    ctor_init.iter().map(|(_, value)| value.as_str()).collect::<Vec<_>>().join(", ")
                )
            } else {
                format!(
                    "{expr_path} {{ {} }}",
                    ctor_init
                        .iter()
                        .map(|(name, value)| format!("{name}: {value}"))
                        .collect::<Vec<_>>()
                        .join(", ")
                )
            };
            if ctor_fallible {
                let _ = writeln!(
                    rs,
                    "    fn new({}) -> PyResult<Self> {{ Ok(Self({body})) }}",
                    ctor_args.join(", ")
                );
            } else {
                let _ = writeln!(
                    rs,
                    "    fn new({}) -> Self {{ Self({body}) }}",
                    ctor_args.join(", ")
                );
            }
            let stub_args: Vec<String> = fields
                .iter()
                .filter_map(|(n, t, _)| {
                    let m = self.map_type(t, target)?;
                    let name = if is_tuple && fields.len() == 1 {
                        "value".into()
                    } else {
                        sanitize_py_ident(n)
                    };
                    Some(format!("{name}: {}", m.py_param_type()))
                })
                .collect();
            let _ = writeln!(pyi, "    def __init__(self, {}) -> None: ...", stub_args.join(", "));
        }

        // ---- inherent methods and associated constants ----
        for imp in impls.get(&target.id).into_iter().flatten() {
            let inner = &imp["inner"]["impl"];
            if impl_trait_name(inner).is_some() || !impl_applies(inner, target) {
                continue;
            }
            // `impl<T: Float> Bounds<T>` applies only to the instantiations
            // that meet its bounds, and nothing here checks them; binding it
            // to `Bounds<i16>` would emit methods that type does not have.
            if !target.generic_args.is_empty() && impl_is_bounded_blanket(inner) {
                for f in impl_members(self.krate, inner, "function") {
                    skips.push((
                        format!("{}::{}", target.py_name, Crate::name(f).unwrap_or("?")),
                        "in a blanket impl with trait bounds, which the generator cannot \
                         check against this instantiation"
                            .into(),
                    ));
                }
                continue;
            }
            for c in impl_members(self.krate, inner, "assoc_const") {
                let cname = Crate::name(c).unwrap_or("?");
                // Only a constant of the bound type itself becomes a class
                // attribute; any other type (an array of it, say) is
                // reported rather than wrapped as if it were one.
                let ty = &c["inner"]["assoc_const"]["type"];
                let is_self = ty["generic"].as_str() == Some("Self")
                    || rdoc::id_key(&ty["resolved_path"]["id"]).is_some_and(|id| id == target.id);
                if !is_self {
                    skips.push((
                        format!("{}::{cname}", target.py_name),
                        "constant is not of the bound type".to_owned(),
                    ));
                    continue;
                }
                let wrap = if target.is_enum {
                    format!("Self::from({expr_path}::{cname})")
                } else {
                    format!("Self({expr_path}::{cname})")
                };
                // A class attribute is computed once and shared, and these
                // classes are mutable (every field has a setter), so a script
                // that did `v = RealVector3d.ZERO; v.i += 1` changed `ZERO` for
                // the whole process. The attribute is a descriptor instead,
                // which builds a fresh value on every access.
                let _ = writeln!(rs, "    #[classattr]");
                let _ = writeln!(
                    rs,
                    "    #[allow(non_snake_case)]\n    fn {cname}() -> crate::manual::FreshConstant {{ \
                     crate::manual::FreshConstant::new(|py| Ok(Py::new(py, {wrap})?.into_any())) }}"
                );
                let _ = writeln!(pyi, "    {cname}: {}", target.py_name);
            }
            for f in impl_members(self.krate, inner, "function") {
                // A method behind a feature, or in an impl that is, keeps the
                // gate (a gated type's whole module is gated already).
                let cfg = match member_cfg(self.krate, &self.features, &target.id, &[imp, f]) {
                    Ok(cfg) => cfg,
                    Err(why) => {
                        skips.push((format!("{}::{}", target.py_name, Crate::name(f).unwrap_or("?")), why));
                        continue;
                    }
                };
                match self.emit_method(f, target, &expr_path, !ctor_args.is_empty(), &field_names) {
                    Ok((code, stub, exception)) => {
                        if let Some(cfg) = cfg.filter(|cfg| target.cfg.as_ref() != Some(cfg)) {
                            let _ = writeln!(rs, "    #[cfg({cfg})]");
                        }
                        rs.push_str(&code);
                        pyi.push_str(&stub);
                        exceptions.extend(exception);
                    }
                    Err(why) => skips.push((
                        format!("{}::{}", target.py_name, Crate::name(f).unwrap_or("?")),
                        why,
                    )),
                }
            }
        }

        // ---- operator overloads ----
        let (ops_rs, ops_pyi, ops_skips) = self.emit_operators(target, impls);
        rs.push_str(&ops_rs);
        pyi.push_str(&ops_pyi);
        skips.extend(ops_skips);

        // `Debug` makes a faithful repr for a small value type, but for a
        // large owned one it dumps the entire structure — `TagFile`'s Debug
        // output is tens of kilobytes, which is unusable at a REPL. Value
        // types are `Copy`; everything else gets a concise repr.
        if traits.contains("Debug") && (traits.contains("Copy") || target.is_enum) {
            let inner = if target.is_enum {
                format!("{path}::from(*self)")
            } else {
                "self.0".to_string()
            };
            let _ = writeln!(
                rs,
                "    fn __repr__(&self) -> String {{ format!(\"{{:?}}\", {inner}) }}"
            );
            let _ = writeln!(pyi, "    def __repr__(self) -> str: ...");
        } else {
            let _ = writeln!(
                rs,
                "    fn __repr__(&self) -> String {{ \"<{} object>\".to_string() }}",
                target.py_name
            );
            let _ = writeln!(pyi, "    def __repr__(self) -> str: ...");
        }
        // PyO3 simple enums are already copyable from Python; adding
        // `__copy__` to one would collide with the generated variants.
        if traits.contains("Copy") && !target.is_enum {
            let _ = writeln!(rs, "    fn __copy__(&self) -> Self {{ *self }}");
            let _ = writeln!(pyi, "    def __copy__(self) -> {}: ...", target.py_name);
            // Without it `copy.deepcopy` falls back to pickling, which a
            // native class with no state hook refuses.
            let _ = writeln!(
                rs,
                "    fn __deepcopy__(&self, _memo: &Bound<'_, PyAny>) -> Self {{ *self }}"
            );
            let _ = writeln!(
                pyi,
                "    def __deepcopy__(self, memo: object) -> {}: ...",
                target.py_name
            );
        }
        // A class with a field-derived constructor pickles through it: the
        // constructor arguments are the state.
        if !ctor_args.is_empty() && !target.is_enum {
            let items = newargs
                .iter()
                // Typed through a `let`, as the getter's return type types
                // it: a `.collect()` has nothing else to infer from.
                .map(|(sig, e)| {
                    format!("pyo3::IntoPyObjectExt::into_bound_py_any({{ let v: {sig} = {e}; v }}, py)?")
                })
                .collect::<Vec<_>>()
                .join(", ");
            let _ = writeln!(
                rs,
                "    fn __getnewargs__<'py>(&self, py: Python<'py>) -> \
                 PyResult<Bound<'py, pyo3::types::PyTuple>> {{ \
                 pyo3::types::PyTuple::new(py, [{items}]) }}"
            );
            let _ = writeln!(pyi, "    def __getnewargs__(self) -> tuple[object, ...]: ...");
        }

        let _ = writeln!(rs, "}}\n");
        (rs, pyi, skips)
    }

    /// Emit a single inherent method (its code, its stub, and the generated
    /// exception class it raises, if any), or explain why it cannot be bound.
    fn emit_method(
        &self,
        f: &Value,
        target: &Target,
        expr_path: &str,
        has_ctor: bool,
        field_names: &BTreeSet<String>,
    ) -> Result<(String, String, Option<String>), String> {
        let name = Crate::name(f).ok_or("unnamed")?;
        let func = &f["inner"]["function"];
        if let Some(why) = unbindable_header(func) {
            return Err(why.into());
        }

        let locals = generic_locals(func)?;
        // A Rust method may be named for a Python keyword (`from`); the
        // Python-facing name gets the same rename as a parameter.
        let py_name = sanitize_py_ident(name);
        if field_names.contains(&py_name)
            || ["get_", "set_"].iter().any(|prefix| {
                py_name.strip_prefix(prefix).is_some_and(|field| field_names.contains(field))
            })
        {
            return Err(format!(
                "method name collides with a field property of the class (`{py_name}`)"
            ));
        }

        let sig = &func["sig"];
        let inputs = sig["inputs"].as_array().ok_or("no inputs")?;
        let takes_self = inputs
            .first()
            .and_then(|i| i.get(0))
            .and_then(Value::as_str)
            == Some("self");
        // An associated function with no receiver becomes a `@staticmethod`.
        // These are overwhelmingly alternative constructors
        // (`RealQuaternion::shortest_arc`, `Matrix4::from_loc_rot_scale`), so
        // dropping them would lose real API. The one exception is a function
        // literally named `new`, which would collide with the field-derived
        // `#[new]` constructor.
        if !takes_self && name == "new" && has_ctor {
            return Err("assoc fn `new` collides with the field-derived constructor".into());
        }

        // `&mut self` in Rust must stay `&mut self` here, or the generated
        // call fails to borrow.
        let mutates_self = takes_self
            && inputs
                .first()
                .and_then(|i| i[1].get("borrowed_ref"))
                .and_then(|r| r.get("is_mutable"))
                .and_then(Value::as_bool)
                .unwrap_or(false);
        // A mirror enum is a `frozen` pyclass, which PyO3 will not borrow
        // mutably; and the call would mutate a temporary converted from
        // `*self`, so the change would be lost even if it built.
        if mutates_self && target.is_enum {
            return Err("`&mut self` on a mirror enum: the class is frozen, and the \
                        change would land on a temporary copy"
                .into());
        }

        let Lowered { args, call, stub_args, args_fallible, exception, exception_class, mapped_out, clone_out, ret_sig, ret_py } =
            self.lower_signature(inputs.iter().skip(if takes_self { 1 } else { 0 }), &sig["output"], target, &locals)?;
        let inner_call = if !takes_self {
            format!("{expr_path}::{name}({})", call.join(", "))
        } else if target.is_enum {
            // The mirror enum holds no Rust value; convert back before
            // dispatching.
            format!("{expr_path}::from(*self).{name}({})", call.join(", "))
        } else {
            format!("self.0.{name}({})", call.join(", "))
        };

        let body = call_body(inner_call, exception.as_deref(), clone_out, mapped_out.as_ref());

        let docs = Crate::docs(f).unwrap_or("");
        let mut rs = String::new();
        for line in self.rust_doc(docs).lines() {
            let _ = writeln!(rs, "    /// {line}");
        }
        let receiver = if mutates_self { "&mut self" } else { "&self" };
        let arglist = match (takes_self, args.is_empty()) {
            (true, true) => receiver.to_string(),
            (true, false) => format!("{receiver}, {}", args.join(", ")),
            (false, _) => args.join(", "),
        };
        if !takes_self {
            let _ = writeln!(rs, "    #[staticmethod]");
        }
        // A fixed-size-array parameter makes the whole call fallible: the
        // length check happens at the boundary, not in `blam-tags`.
        let fallible = exception.is_some() || args_fallible;
        if fallible {
            let _ = writeln!(
                rs,
                "    fn {py_name}({arglist}) -> PyResult<{ret_sig}> {{ Ok({body}) }}"
            );
        } else {
            let _ = writeln!(rs, "    fn {py_name}({arglist}) -> {ret_sig} {{ {body} }}");
        }

        let stub_self = match (takes_self, stub_args.is_empty()) {
            (true, true) => "self".to_string(),
            (true, false) => format!("self, {}", stub_args.join(", ")),
            (false, _) => stub_args.join(", "),
        };
        let decorator = if takes_self { "" } else { "    @staticmethod\n" };
        let pyi = format!(
            "{decorator}    def {py_name}({stub_self}) -> {ret_py}:{}\n",
            stub_body(&self.py_doc(docs), "        ")
        );
        Ok((rs, pyi, exception_class))
    }

    /// Emit operator dunders. Rust allows several impls of one operator on a
    /// type (differing in RHS); Python permits only one method, so multiple
    /// impls collapse into a single dunder that dispatches on argument type.
    /// Returns the code, the stubs, and the operator impls that could not be
    /// bound, each with the reason, for the coverage report.
    fn emit_operators(
        &self,
        target: &Target,
        impls: &HashMap<String, Vec<&Value>>,
    ) -> (String, String, Vec<(String, String)>) {
        let mut by_dunder: DunderImpls<'_> = BTreeMap::new();
        let mut skips = Vec::new();

        for imp in impls.get(&target.id).into_iter().flatten() {
            let inner = &imp["inner"]["impl"];
            if !impl_applies(inner, target) {
                continue;
            }
            let Some(tr) = impl_trait_name(inner) else { continue };
            let Some(&(_, dunder, sym)) = OPS.iter().find(|(t, _, _)| *t == tr) else { continue };
            let skipped = format!("{}::{dunder}", target.py_name);
            let Some(f) = impl_members(self.krate, inner, "function").into_iter().next() else {
                skips.push((skipped, format!("`{tr}` impl has no function member")));
                continue;
            };
            let sig = &f["inner"]["function"]["sig"];
            let inputs = sig["inputs"].as_array().cloned().unwrap_or_default();

            // `Output` is an associated type on the impl, not in the fn
            // signature — resolve it from the impl's `assoc_type` member.
            let out = impl_members(self.krate, inner, "assoc_type")
                .into_iter()
                .find(|a| Crate::name(a) == Some("Output"))
                .and_then(|a| a["inner"]["assoc_type"].get("type").cloned())
                .unwrap_or(Value::Null);
            let Some(ret) = self.map_type(&out, target) else {
                skips.push((skipped, "operator Output has no Python mapping".into()));
                continue;
            };

            let rhs = match inputs.get(1) {
                None => Mapped::Prim("()".into()), // unary (Neg)
                Some(i) => match self.map_type(&i[1], target) {
                    Some(m) => m,
                    None => {
                        skips.push((skipped, "operator RHS has no Python mapping".into()));
                        continue;
                    }
                },
            };
            by_dunder.entry(dunder).or_insert_with(|| (sym, Vec::new())).1.push((rhs, ret));
        }

        let mut rs = String::new();
        let mut pyi = String::new();

        for (dunder, (sym, mut variants)) in by_dunder {
            if dunder == "__neg__" {
                let (_, ret) = &variants[0];
                let _ = writeln!(
                    rs,
                    "    fn __neg__(&self) -> {} {{ {} }}",
                    ret.rust_sig(),
                    ret.wrap_native("-self.0")
                );
                let _ = writeln!(pyi, "    def __neg__(self) -> {}: ...", ret.py_type());
                continue;
            }
            if variants.len() == 1 {
                let (rhs, ret) = &variants[0];
                let _ = writeln!(
                    rs,
                    "    fn {dunder}(&self, rhs: {}) -> {} {{ {} }}",
                    rhs.rust_sig(),
                    ret.rust_sig(),
                    ret.wrap_native(&format!("self.0 {sym} {}", rhs.to_native("rhs")))
                );
                let _ = writeln!(
                    pyi,
                    "    def {dunder}(self, rhs: {}) -> {}: ...",
                    rhs.py_param_type(),
                    ret.py_type()
                );
            } else {
                // Deterministic order so regeneration produces no diff.
                variants.sort_by_key(|(r, _)| r.rust_sig());
                let _ = writeln!(
                    rs,
                    "    fn {dunder}<'py>(&self, rhs: &Bound<'py, PyAny>) \
                     -> PyResult<Bound<'py, PyAny>> {{"
                );
                for (rhs, ret) in &variants {
                    let _ = writeln!(
                        rs,
                        "        if let Ok(v) = rhs.extract::<{}>() {{",
                        rhs.rust_sig()
                    );
                    let _ = writeln!(
                        rs,
                        "            return Ok({}.into_pyobject(rhs.py())?.into_any());",
                        ret.wrap_native(&format!("self.0 {sym} {}", rhs.to_native("v")))
                    );
                    let _ = writeln!(rs, "        }}");
                }
                // `NotImplemented` rather than a `TypeError`, so Python goes
                // on to try the other operand's reflected method, as it does
                // for a single-impl dunder whose argument fails to extract.
                let _ = writeln!(
                    rs,
                    "        Ok(rhs.py().NotImplemented().into_bound(rhs.py()))"
                );
                let _ = writeln!(rs, "    }}");
                let union = variants
                    .iter()
                    .map(|(r, _)| r.py_param_type())
                    .collect::<BTreeSet<_>>()
                    .into_iter()
                    .collect::<Vec<_>>()
                    .join(" | ");
                let rets = variants
                    .iter()
                    .map(|(_, r)| r.py_type())
                    .collect::<BTreeSet<_>>()
                    .into_iter()
                    .collect::<Vec<_>>()
                    .join(" | ");
                let _ = writeln!(pyi, "    def {dunder}(self, rhs: {union}) -> {rets}: ...");
            }
        }
        (rs, pyi, skips)
    }

    /// The coverage report — what was bound, what was not, and why.
    fn coverage(&self, targets: &[&Target], unmapped: &[(String, String)]) -> String {
        let mut out = String::new();
        let _ = writeln!(out, "# Binding coverage\n");
        let _ = writeln!(
            out,
            "Generated by `blam-tags-bindgen`. Do not edit by hand — \
             regenerate with `cargo run -p blam-tags-bindgen`.\n"
        );
        let (manual, generated): (Vec<&Target>, Vec<&Target>) =
            targets.iter().copied().partition(|t| t.is_manual);
        let _ = writeln!(out, "## Generated classes ({})\n", generated.len());
        for t in &generated {
            let alias = if t.aliases.is_empty() {
                String::new()
            } else {
                format!(" (aliases: {})", t.aliases.join(", "))
            };
            let _ = writeln!(out, "- `{}` ← `{}`{alias}", t.py_name, t.concrete_path());
        }
        let _ = writeln!(out, "\n## Hand-written classes ({})\n", manual.len());
        for t in &manual {
            let _ = writeln!(out, "- `{}` ← `{}` (`{}` in `src/manual/`)", t.py_name, t.concrete_path(), t.wrapper);
        }
        let _ = writeln!(out, "\n## Not generated ({})\n", self.skipped.len());
        let mut sk = self.skipped.clone();
        sk.sort();
        for (what, why) in &sk {
            let _ = writeln!(out, "- `{what}` — {why}");
        }
        let _ = writeln!(out, "\n## Members skipped within generated classes ({})\n", unmapped.len());
        let mut um = unmapped.to_vec();
        um.sort();
        for (what, why) in &um {
            let _ = writeln!(out, "- `{what}` — {why}");
        }
        out
    }
}

/// The set of trait names implemented for a type.
fn trait_set<'a>(
    impls: &'a HashMap<String, Vec<&Value>>,
    target: &Target,
) -> BTreeSet<&'a str> {
    impls
        .get(&target.id)
        .into_iter()
        .flatten()
        .filter(|imp| impl_applies(&imp["inner"]["impl"], target))
        .filter_map(|imp| impl_trait_name(&imp["inner"]["impl"]))
        .collect()
}

/// `true` if an impl block applies to this particular monomorphization.
///
/// A generic type's impls are not uniform across its instantiations:
/// `impl Bounds<f32>` provides `contains`/`range`, but `Bounds<i16>` has
/// neither. Without this filter every instantiation inherits every impl and
/// the generated code fails to compile — or worse, compiles against the
/// wrong one. A blanket `impl<T> Bounds<T>`, which is what the derives
/// produce, is taken to apply to all instantiations *whatever its bounds*:
/// a derive's `T: Clone` is met by every instantiation the policy declares,
/// and trait impls are kept on that assumption. An inherent blanket impl
/// with bounds is excluded separately (see [`impl_is_bounded_blanket`]).
///
/// Only type arguments count: a lifetime-only type has none, and its impls
/// (`impl<'a> Foo<'a>`) apply to it as a whole.
fn impl_applies(imp_inner: &Value, target: &Target) -> bool {
    let args = imp_inner
        .get("for")
        .and_then(|f| f.get("resolved_path"))
        .and_then(|r| r.get("args"))
        .and_then(|a| a.get("angle_bracketed"))
        .and_then(|a| a.get("args"))
        .and_then(Value::as_array);
    let Some(args) = args else { return true };
    let args: Vec<&Value> = args.iter().filter(|arg| arg.get("type").is_some()).collect();
    if args.is_empty() {
        return true;
    }
    if target.generic_args.len() != args.len() {
        return false;
    }
    args.iter().zip(&target.generic_args).all(|(arg, want)| {
        let Some(t) = arg.get("type") else { return true };
        if t.get("generic").is_some() {
            return true;
        }
        t.get("primitive").and_then(Value::as_str) == Some(want.as_str())
            || t.get("resolved_path")
                .and_then(|r| r.get("path"))
                .and_then(Value::as_str)
                == Some(want.as_str())
    })
}

/// `true` if an impl is generic over its type's parameter (`impl<T>
/// Bounds<T>`) and constrains it, through a bound on the parameter or a
/// `where` clause. Whether a given instantiation meets those constraints is
/// not something the generator can tell.
fn impl_is_bounded_blanket(imp_inner: &Value) -> bool {
    let generics = &imp_inner["generics"];
    let bounded_param = generics["params"].as_array().into_iter().flatten().any(|p| {
        p["kind"]["type"]["bounds"].as_array().is_some_and(|b| !b.is_empty())
    });
    let has_where = generics["where_predicates"].as_array().is_some_and(|w| !w.is_empty());
    let over_param = imp_inner["for"]["resolved_path"]["args"]["angle_bracketed"]["args"]
        .as_array()
        .into_iter()
        .flatten()
        .any(|a| a["type"].get("generic").is_some());
    over_param && (bounded_param || has_where)
}

/// A function's own generic parameters, resolved for Python.
///
/// Most need a policy-declared instantiation, but `P: AsRef<Path>` is by far
/// the most common shape in this crate and has a single obvious Python form.
/// Lifetime parameters (`fn x<'a>(&'a self) -> &'a str`) need nothing.
fn generic_locals(func: &Value) -> Result<BTreeMap<String, Mapped>, String> {
    let mut locals = BTreeMap::new();
    for param in func["generics"]["params"].as_array().into_iter().flatten() {
        if param["kind"].get("lifetime").is_some() {
            continue;
        }
        let pname = param["name"].as_str().unwrap_or("");
        if bound_is_as_ref_path(param) {
            locals.insert(pname.to_string(), Mapped::Path);
        } else {
            return Err(format!("generic parameter `{pname}` needs a policy-declared instantiation"));
        }
    }
    Ok(locals)
}

/// `text` with intra-doc link brackets removed: ``[`x`]`` becomes `` `x` ``.
/// A link with an explicit target (`[`x`](…)`, `[`x`][…]`) is left alone.
fn strip_intra_doc_links(text: &str) -> String {
    let mut out = String::with_capacity(text.len());
    let mut rest = text;
    while let Some(open) = rest.find("[`") {
        out.push_str(&rest[..open]);
        let after = &rest[open + 1..];
        match after[1..].find("`]") {
            Some(close) => {
                let span = &after[..close + 2];
                let next = after[close + 3..].chars().next();
                if matches!(next, Some('(' | '[')) {
                    out.push('[');
                    out.push_str(span);
                    out.push(']');
                } else {
                    out.push_str(span);
                }
                rest = &after[close + 3..];
            }
            None => {
                out.push_str(&rest[open..]);
                rest = "";
            }
        }
    }
    out.push_str(rest);
    out
}

/// The first paragraph of a doc, on one line; `None` when it is empty.
fn doc_summary(docs: &str) -> Option<String> {
    let first = docs.trim().split("\n\n").next()?;
    let line = first.split_whitespace().collect::<Vec<_>>().join(" ");
    (!line.is_empty()).then_some(line)
}

/// `text` as a Python triple-quoted string literal. A backslash (as in a tag
/// path, `objects\characters`) would otherwise start an escape, and a `"""`
/// or a closing `"` would end the literal early.
fn py_docstring(text: &str) -> String {
    let mut escaped = text.replace('\\', "\\\\").replace("\"\"\"", "\\\"\\\"\\\"");
    if escaped.ends_with('"') {
        escaped.pop();
        escaped.push_str("\\\"");
    }
    format!("\"\"\"{escaped}\"\"\"")
}

/// A stub `def`'s body after its `:`: ` ...` with no doc, or the summary of
/// `docs` (already through `Emitter::py_doc`) as a docstring on the next line
/// at `indent`.
fn stub_body(docs: &str, indent: &str) -> String {
    match doc_summary(docs) {
        None => " ...".to_string(),
        Some(summary) => format!("\n{indent}{}", py_docstring(&summary)),
    }
}

/// `true` if the item declares type parameters.
fn type_is_generic(item: &Value) -> bool {
    let kind = Crate::kind(item).unwrap_or("");
    item["inner"][kind]["generics"]["params"]
        .as_array()
        .map(|params| {
            params
                .iter()
                .any(|p| p.get("kind").and_then(|k| k.get("type")).is_some())
        })
        .unwrap_or(false)
}

/// Whether a type takes a lifetime parameter: it borrows, and a pyclass
/// must own its value.
fn type_borrows(item: &Value) -> bool {
    let kind = Crate::kind(item).unwrap_or("");
    item["inner"][kind]["generics"]["params"]
        .as_array()
        .is_some_and(|params| params.iter().any(|p| p.get("kind").and_then(|k| k.get("lifetime")).is_some()))
}

/// A struct's public fields as `(name, type, docs)`.
fn struct_fields(krate: &Crate, item: &Value) -> Vec<(String, Value, String)> {
    let Some(kind) = item["inner"]["struct"]["kind"].as_object() else {
        return Vec::new();
    };
    let ids: Vec<String> = match kind.keys().next().map(String::as_str) {
        Some("plain") => item["inner"]["struct"]["kind"]["plain"]["fields"]
            .as_array()
            .map(|a| a.iter().filter_map(rdoc::id_key).collect())
            .unwrap_or_default(),
        Some("tuple") => item["inner"]["struct"]["kind"]["tuple"]
            .as_array()
            .map(|a| a.iter().filter_map(rdoc::id_key).collect())
            .unwrap_or_default(),
        _ => Vec::new(),
    };
    let is_tuple = kind.keys().next().map(String::as_str) == Some("tuple");
    ids.iter()
        .enumerate()
        .filter_map(|(i, id)| {
            let f = krate.item(id)?;
            if !Crate::is_public(f) {
                return None;
            }
            let name = if is_tuple {
                i.to_string()
            } else {
                Crate::name(f)?.to_string()
            };
            let docs = Crate::docs(f).unwrap_or("").to_string();
            Some((name, f["inner"]["struct_field"].clone(), docs))
        })
        .collect()
}

/// A resolved path's type arguments as the policy spells a monomorphization's
/// (`Bounds<f32>` → `["f32"]`): a primitive by name, a path by its last
/// segment. Empty when any argument is something else.
fn type_arg_names(rp: &Value) -> Vec<String> {
    let Some(args) = rp
        .get("args")
        .and_then(|a| a.get("angle_bracketed"))
        .and_then(|a| a.get("args"))
        .and_then(Value::as_array)
    else {
        return Vec::new();
    };
    let names: Option<Vec<String>> = args
        .iter()
        .filter_map(|a| a.get("type"))
        .map(|t| {
            t.get("primitive").and_then(Value::as_str).map(str::to_string).or_else(|| {
                t.get("resolved_path")
                    .and_then(|r| r.get("path"))
                    .and_then(Value::as_str)
                    .and_then(|p| p.rsplit("::").next())
                    .map(str::to_string)
            })
        })
        .collect();
    names.unwrap_or_default()
}

/// The first concrete type argument of a resolved path (`Vec<T>` → `T`).
fn first_type_arg(rp: &Value) -> Option<Value> {
    rp.get("args")?
        .get("angle_bracketed")?
        .get("args")?
        .as_array()?
        .iter()
        .find_map(|a| a.get("type").cloned())
}

/// Make a Rust parameter name safe to use as a Python identifier. Names that
/// are Python keywords (but valid Rust identifiers, e.g. `from`) get a trailing
/// underscore so the emitted `.pyi` parses and pyo3 exposes a callable kwarg.
fn sanitize_py_ident(name: &str) -> String {
    const PY_KEYWORDS: &[&str] = &[
        "False", "None", "True", "and", "as", "assert", "async", "await", "break",
        "class", "continue", "def", "del", "elif", "else", "except", "finally",
        "for", "from", "global", "if", "import", "in", "is", "lambda", "nonlocal",
        "not", "or", "pass", "raise", "return", "try", "while", "with", "yield",
    ];
    if PY_KEYWORDS.contains(&name) {
        format!("{name}_")
    } else {
        name.to_string()
    }
}

/// A function signature lowered for binding: see `Emitter::lower_signature`.
struct Lowered {
    /// The wrapper's Rust parameters (`name: Type`).
    args: Vec<String>,
    /// The arguments converted to the engine's types, for the call.
    call: Vec<String>,
    /// The stub's parameters (`name: annotation`).
    stub_args: Vec<String>,
    /// `true` if converting some argument can fail.
    args_fallible: bool,
    /// The exception a `Result` return's error maps to (its Rust path).
    exception: Option<String>,
    /// The generated exception class that exception needs, if any.
    exception_class: Option<String>,
    /// The mapped return type, `None` for `()`.
    mapped_out: Option<Mapped>,
    /// `true` if the returned value has to be cloned out of a borrow.
    clone_out: bool,
    /// The wrapper's Rust return type.
    ret_sig: String,
    /// The stub's return annotation.
    ret_py: String,
}

/// The body of a wrapper around `inner_call`: errors mapped to `exception`,
/// a borrowed result cloned, and the value wrapped for Python.
fn call_body(inner_call: String, exception: Option<&str>, clone_out: bool, mapped_out: Option<&Mapped>) -> String {
    let call_expr = match exception {
        None => inner_call,
        Some(exc) => format!("{inner_call}.map_err(|e| {exc}::new_err(e.to_string()))?"),
    };
    let call_expr = if clone_out { format!("{call_expr}.clone()") } else { call_expr };
    match mapped_out {
        None => call_expr,
        Some(m) => m.wrap_native(&call_expr),
    }
}

/// The `cfg` predicate an item needs in the generated code, from the crate
/// features it and its modules sit behind; `None` when it needs none.
fn cfg_predicate(krate: &Crate, features: &FeatureMap, id: &str) -> Result<Option<String>, String> {
    wheel_predicate(features, &krate.cfg_features(id)?)
}

/// [`cfg_predicate`] for members of the type `owner` (an impl block, a
/// method): the owner's own gates and each member's attributes.
fn member_cfg(krate: &Crate, features: &FeatureMap, owner: &str, members: &[&Value]) -> Result<Option<String>, String> {
    let mut gates = krate.cfg_features(owner)?;
    let owner_crate = krate
        .paths
        .get(owner)
        .and_then(|p| p.get("path")?.as_array()?.first()?.as_str())
        .unwrap_or_default()
        .to_owned();
    for member in members {
        gates.extend(item_cfg_features(member)?.into_iter().map(|f| (owner_crate.clone(), f)));
    }
    wheel_predicate(features, &gates)
}

/// The engine features `gates` names, as a predicate over blam-tags-py's
/// own features (`feature = "iostore"`, or `all(…)` for several).
fn wheel_predicate(features: &FeatureMap, gates: &[(String, String)]) -> Result<Option<String>, String> {
    let mut wheel = BTreeSet::new();
    for gate in gates {
        let Some(feature) = features.get(gate) else {
            return Err(format!(
                "behind `{}`'s `{}` feature, which no blam-tags-py feature enables",
                gate.0, gate.1
            ));
        };
        wheel.insert(format!("feature = \"{feature}\""));
    }
    Ok(match wheel.len() {
        0 => None,
        1 => wheel.into_iter().next(),
        _ => Some(format!("all({})", wheel.into_iter().collect::<Vec<_>>().join(", "))),
    })
}

/// Whether any field of a struct has a `cfg` of its own (or one that cannot
/// be read).
fn has_gated_fields(krate: &Crate, item: &Value) -> bool {
    let kind = &item["inner"]["struct"]["kind"];
    let fields = kind["plain"]["fields"].as_array().or_else(|| kind["tuple"].as_array());
    fields.into_iter().flatten().filter_map(rdoc::id_key).filter_map(|id| krate.item(&id)).any(|field| {
        !matches!(item_cfg_features(field), Ok(gates) if gates.is_empty())
    })
}

/// A gated class's code, in a module of its own under the gate, so that
/// its struct, impls and conversions come and go together.
fn gated_module(cfg: &str, name: &str, code: &str) -> String {
    format!(
        "#[cfg({cfg})]\nmod gated_{name} {{\nuse super::*;\n\n{code}}}\n#[cfg({cfg})]\npub use gated_{name}::*;\n\n"
    )
}

/// The Python submodules functions go in, as `::` paths with every
/// ancestor (`math`, `math::real_math`); the top of the extension is `""`.
struct ModuleTree {
    modules: BTreeSet<String>,
}

impl ModuleTree {
    fn new(paths: impl Iterator<Item = String>) -> Self {
        let mut modules = BTreeSet::new();
        for path in paths.filter(|p| !p.is_empty()) {
            let segments: Vec<&str> = path.split("::").collect();
            for depth in 1..=segments.len() {
                modules.insert(segments[..depth].join("::"));
            }
        }
        Self { modules }
    }

    fn modules(&self) -> impl Iterator<Item = &String> {
        self.modules.iter()
    }

    /// The names of `parent`'s direct submodules, in order.
    fn children(&self, parent: &str) -> Vec<String> {
        self.modules
            .iter()
            .filter_map(|m| {
                let rest = if parent.is_empty() { m.as_str() } else { m.strip_prefix(parent)?.strip_prefix("::")? };
                (!rest.contains("::")).then(|| rest.to_owned())
            })
            .collect()
    }

    /// The stub file for a module, under the stub package: a package's
    /// `__init__.pyi` when it has submodules, a plain `.pyi` when not.
    fn stub_file(&self, module: &str) -> String {
        let path = module.replace("::", "/");
        if self.children(module).is_empty() { format!("{path}.pyi") } else { format!("{path}/__init__.pyi") }
    }
}

/// One submodule's stubs: its functions, the classes they name (imported
/// from the extension, which keeps every class at its top) and its own
/// submodules.
fn submodule_stub(root: &str, module: &str, children: &[String], body: &str, class_names: &[&str]) -> String {
    let mut out = format!(
        "# @generated by blam-tags-bindgen. DO NOT EDIT.\n# Python type stubs for `{root}.{}`.\n\n",
        module.replace("::", ".")
    );
    if body.contains("os.PathLike") {
        out.push_str("import os\n");
    }
    let mut used: Vec<&str> = class_names.iter().copied().filter(|name| mentions(body, name)).collect();
    used.sort_unstable();
    if !used.is_empty() {
        let _ = writeln!(out, "from {root} import {}", used.join(", "));
    }
    for child in children {
        let _ = writeln!(out, "from . import {child} as {child}");
    }
    if !out.ends_with("\n\n") {
        out.push('\n');
    }
    out.push_str(body);
    out
}

/// Whether `text` uses the identifier `name` as a whole word.
fn mentions(text: &str, name: &str) -> bool {
    let word = |c: Option<char>| c.is_some_and(|c| c.is_ascii_alphanumeric() || c == '_');
    text.match_indices(name).any(|(at, _)| {
        !word(text[..at].chars().next_back()) && !word(text[at + name.len()..].chars().next())
    })
}

/// The registration of one Python submodule and its own submodules, at
/// `depth` (1 for a child of the extension, whose module is `m`). Each is
/// created under its full dotted name, attached to its parent, and entered
/// in `sys.modules`, so `import blam_tags.math.real_math` finds it. A
/// submodule whose every function shares one `cfg` is created only under it.
fn register_submodule(
    rs: &mut String,
    root: &str,
    tree: &ModuleTree,
    functions: &[EmittedFunction],
    path: &str,
    depth: usize,
    enclosing: Option<&String>,
) {
    let inside = |f: &&EmittedFunction| f.module == path || f.module.starts_with(&format!("{path}::"));
    let mut gates = functions.iter().filter(inside).map(|f| f.cfg.as_ref());
    let first = gates.next().flatten();
    let module_cfg = first.filter(|cfg| gates.all(|other| other == Some(*cfg)));
    let outer = "    ".repeat(depth);
    let inner = "    ".repeat(depth + 1);
    if let Some(cfg) = module_cfg.filter(|cfg| Some(*cfg) != enclosing) {
        let _ = writeln!(rs, "{outer}#[cfg({cfg})]");
    }
    let context = module_cfg.or(enclosing);
    let dotted = format!("{root}.{}", path.replace("::", "."));
    let name = path.rsplit("::").next().unwrap_or(path);
    let parent = if depth == 1 { "m".to_owned() } else { format!("m{}", depth - 1) };
    let _ = writeln!(rs, "{outer}{{");
    let _ = writeln!(rs, "{inner}let m{depth} = PyModule::new(m.py(), \"{dotted}\")?;");
    for f in functions.iter().filter(|f| f.module == path) {
        if let Some(cfg) = f.cfg.as_ref().filter(|cfg| Some(*cfg) != context) {
            let _ = writeln!(rs, "{inner}#[cfg({cfg})]");
        }
        let _ = writeln!(rs, "{inner}m{depth}.add_function(pyo3::wrap_pyfunction!({}, &m{depth})?)?;", f.ident);
    }
    for child in tree.children(path) {
        register_submodule(rs, root, tree, functions, &format!("{path}::{child}"), depth + 1, context);
    }
    let _ = writeln!(rs, "{inner}{parent}.add(\"{name}\", &m{depth})?;");
    let _ = writeln!(rs, "{inner}m.py().import(\"sys\")?.getattr(\"modules\")?.set_item(\"{dotted}\", &m{depth})?;");
    let _ = writeln!(rs, "{outer}}}");
}

/// Whether a rustdoc parameter name is a plain identifier, rather than a
/// pattern (`[x, y, z]`, `(a, b)`) or the wildcard `_`.
fn is_plain_ident(name: &str) -> bool {
    let mut chars = name.chars();
    chars.next().is_some_and(|c| c.is_ascii_alphabetic() || c == '_')
        && chars.all(|c| c.is_ascii_alphanumeric() || c == '_')
        && name != "_"
}

/// The error for two items that share the bare name `where_` is keyed by.
fn bare_name_collision(where_: &str, first: &str, second: &str) -> String {
    format!(
        "`{first}` and `{second}` share a bare name, and {where_} is keyed by bare name, \
         so one would silently stand for the other; rename one, or settle it in \
         bindings.toml (skip one's module with a nested `[module.\"a::b\"]` key, \
         or give a type a `[types.X]` rule)"
    )
}

/// The crate-qualified Rust path of the item `id`, with the rustdoc crate
/// name replaced by `krate_name` (the name the bindings import it as). That
/// writes a `blam_tags_core::…` item as `blam_tags::…`, which resolves
/// through the engine's `pub use blam_tags_core::*;`.
fn qualified_path(krate: &Crate, krate_name: &str, id: &str) -> String {
    krate
        .paths
        .get(id)
        .and_then(|p| p.get("path"))
        .and_then(Value::as_array)
        .map(|segs| {
            let mut parts: Vec<String> = segs
                .iter()
                .filter_map(Value::as_str)
                .map(str::to_string)
                .collect();
            if let Some(first) = parts.first_mut() {
                krate_name.clone_into(first);
            }
            parts.join("::")
        })
        .unwrap_or_default()
}

/// Preamble shared by both generated files.
fn header(rs: &mut String, pyi: &mut String, module: &str) {
    let banner = "// @generated by blam-tags-bindgen. DO NOT EDIT.\n\
                  // Regenerate with `cargo run -p blam-tags-bindgen`.\n";
    rs.push_str(banner);
    rs.push_str("#![allow(clippy::all)]\n");
    // PyO3 fixes these shapes: a `#[pymethods]` receiver is `&self` whatever the
    // class's size, and an argument extracted from Python arrives owned.
    rs.push_str("#![allow(clippy::trivially_copy_pass_by_ref, clippy::needless_pass_by_value)]\n");
    rs.push_str("use pyo3::prelude::*;\n");
    rs.push_str("use pyo3::types::PyAny;\n");
    // Always used: every hand-written type (`TagFile` and the rest) appears
    // in some generated signature.
    rs.push_str("use crate::manual::*;\n\n");
    rs.push_str(
        "/// Convert a Python-supplied list into a fixed-size Rust array,\n\
         /// reporting the arity mismatch as a Python `ValueError` rather than\n\
         /// panicking.\n\
         fn __seq_to_array<T, const N: usize>(v: Vec<T>) -> PyResult<[T; N]> {\n\
         \x20   let got = v.len();\n\
         \x20   <[T; N]>::try_from(v).map_err(|_| {\n\
         \x20       pyo3::exceptions::PyValueError::new_err(format!(\n\
         \x20           \"expected a sequence of {N} elements, got {got}\"\n\
         \x20       ))\n\
         \x20   })\n\
         }\n\n",
    );
    let _ = writeln!(
        pyi,
        "# @generated by blam-tags-bindgen. DO NOT EDIT.\n\
         # Python type stubs for `{module}`.\n\
         \nimport os\nfrom typing import ClassVar\n"
    );
}

/// The names of a type's declared type parameters, in declaration order.
fn type_param_names(item: &Value) -> Vec<String> {
    let kind = Crate::kind(item).unwrap_or("");
    item["inner"][kind]["generics"]["params"]
        .as_array()
        .map(|params| {
            params
                .iter()
                .filter(|p| p.get("kind").and_then(|k| k.get("type")).is_some())
                .filter_map(|p| p.get("name").and_then(Value::as_str).map(str::to_string))
                .collect()
        })
        .unwrap_or_default()
}

/// `true` if every variant of an enum is a unit variant, which is the only
/// shape PyO3 can mirror directly as a Python enum.
fn enum_is_fieldless(krate: &Crate, item: &Value) -> bool {
    item["inner"]["enum"]["variants"]
        .as_array()
        .map(|vs| {
            vs.iter().all(|vid| {
                rdoc::id_key(vid)
                    .and_then(|vid| krate.item(&vid))
                    .and_then(|v| v["inner"]["variant"].get("kind"))
                    .and_then(Value::as_str)
                    == Some("plain")
            })
        })
        .unwrap_or(false)
}

/// An enum's variants as `(name, docs)`, in declaration order.
fn enum_variants(krate: &Crate, item: &Value) -> Vec<(String, String)> {
    item["inner"]["enum"]["variants"]
        .as_array()
        .map(|vs| {
            vs.iter()
                .filter_map(|vid| krate.item(&rdoc::id_key(vid)?))
                .filter_map(|v| {
                    let name = Crate::name(v)?.to_string();
                    Some((name, Crate::docs(v).unwrap_or("").to_string()))
                })
                .collect()
        })
        .unwrap_or_default()
}

/// Split a `Result<T, E>` type into its ok half and its error half.
///
/// A one-argument alias (`io::Result<T>`, `anyhow::Result<T>`, a crate's own
/// `Result<T>`) names no error type, so the alias itself says what it is: a
/// crate-local alias by the error its definition names, an external one by
/// where it lives — `std::io`'s gives `std::io::Error`, any other gives the
/// `Error` beside it (`anyhow::Error`), which [`Emitter::exception_for`] maps
/// to the catch-all. Treating every such alias as `io::Result` raised
/// `OSError` for an `anyhow` parse failure.
fn split_result(krate: &Crate, ty: &Value) -> Option<(Value, Value)> {
    let rp = ty.get("resolved_path")?;
    let path = rp.get("path")?.as_str()?;
    if path.rsplit("::").next()? != "Result" {
        return None;
    }
    let args = rp.get("args")?.get("angle_bracketed")?.get("args")?.as_array()?;
    let ok = args.first()?.get("type")?.clone();
    let err = match args.get(1).and_then(|a| a.get("type")) {
        Some(err) => err.clone(),
        None => alias_error(krate, rp, path),
    };
    Some((ok, err))
}

/// The error type a one-argument `Result` alias stands for, as a type value
/// [`Emitter::exception_for`] reads. See [`split_result`].
fn alias_error(krate: &Crate, rp: &Value, written: &str) -> Value {
    let id = rp.get("id").and_then(rdoc::id_key);
    // A crate-local alias is documented: read the error its definition names.
    if let Some(definition) = id.as_deref().and_then(|id| krate.item(id))
        && let Some(aliased) = definition.get("inner").and_then(|inner| inner.get("type_alias")).and_then(|alias| alias.get("type"))
        && let Some((_, err)) = split_result(krate, aliased)
    {
        return err;
    }
    // An external alias is only named: its full path says whose it is. The
    // standard library's sits under `std::io` (or `core::io` in rustdoc's
    // paths), whatever the use site wrote.
    let segments: Vec<String> = id
        .as_deref()
        .and_then(|id| krate.paths.get(id))
        .and_then(|entry| entry.get("path"))
        .and_then(Value::as_array)
        .map(|segments| segments.iter().filter_map(Value::as_str).map(str::to_owned).collect())
        .unwrap_or_else(|| written.split("::").map(str::to_owned).collect());
    let in_io = matches!(segments.first().map(String::as_str), Some("std" | "core" | "alloc" | "io"))
        && segments.iter().any(|segment| segment == "io");
    let error = if in_io {
        "std::io::Error".to_owned()
    } else {
        let owner = &segments[..segments.len().saturating_sub(1)];
        if owner.is_empty() { "Error".to_owned() } else { format!("{}::Error", owner.join("::")) }
    };
    serde_json::json!({ "resolved_path": { "path": error } })
}

/// Why a function's header keeps it out of the bindings, if it does. An
/// `unsafe fn` would be called outside any `unsafe` block, and an `async fn`
/// would hand Python the future as if it were the value; both fail to build,
/// so each is skipped with its reason in COVERAGE.md instead.
fn unbindable_header(func: &Value) -> Option<&'static str> {
    let header = &func["header"];
    if header["is_unsafe"].as_bool().unwrap_or(false) {
        return Some("`unsafe fn`: its safety contract cannot be upheld from Python");
    }
    if header["is_async"].as_bool().unwrap_or(false) {
        return Some("`async fn`: Python would receive the future, not its value");
    }
    None
}

/// `true` if a generic parameter's only bound is `AsRef<Path>`.
fn bound_is_as_ref_path(param: &Value) -> bool {
    let Some(bounds) = param["kind"]["type"]["bounds"].as_array() else {
        return false;
    };
    bounds.len() == 1
        && bounds[0]
            .get("trait_bound")
            .and_then(|b| b.get("trait"))
            .map(|t| {
                t.get("path").and_then(Value::as_str) == Some("AsRef")
                    && serde_json::to_string(t).unwrap_or_default().contains("Path")
            })
            .unwrap_or(false)
}

/// `true` if rustdoc reports the struct as having fields it did not list —
/// i.e. private ones. Such a struct cannot be constructed from outside the
/// crate, so no `#[new]` may be derived from its public fields.
fn struct_has_stripped_fields(item: &Value) -> bool {
    let k = &item["inner"]["struct"]["kind"];
    k["plain"]["has_stripped_fields"].as_bool().unwrap_or(false)
        || k["tuple"]
            .as_array()
            .map(|a| a.iter().any(Value::is_null))
            .unwrap_or(false)
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;

    /// A crate holding one public fieldless struct per `(id, module, name)`.
    fn synthetic_crate(types: &[(&str, &str, &str)]) -> Crate {
        let mut index = HashMap::new();
        let mut paths = HashMap::new();
        for &(id, module, name) in types {
            index.insert(
                id.to_owned(),
                serde_json::json!({
                    "name": name,
                    "visibility": "public",
                    "docs": "",
                    "inner": { "struct": { "kind": "unit", "generics": { "params": [] }, "impls": [] } },
                }),
            );
            paths.insert(
                id.to_owned(),
                serde_json::json!({ "path": ["blam_tags", module, name], "kind": "struct", "crate_id": 0 }),
            );
        }
        Crate { index, paths, roots: vec!["0".to_owned()], module_ids: Default::default() }
    }

    fn policy(text: &str) -> Policy {
        toml::from_str(text).expect("a valid policy")
    }

    const OPTIONS: &str = "[options]\nkrate = \"blam_tags\"\npython_module = \"blam_tags\"\n";

    /// Two auto modules each holding a `Material` both reached the registry
    /// under the one key, and whichever came last in hash-map order won.
    #[test]
    fn two_generated_types_of_one_name_are_refused() {
        let krate = synthetic_crate(&[("1", "render", "Material"), ("2", "shader", "Material")]);
        let rules = policy(&format!(
            "{OPTIONS}[module.render]\nstrategy = \"auto\"\n[module.shader]\nstrategy = \"auto\"\n"
        ));
        let error = Emitter::new(&krate, &rules).err().expect("a collision");
        assert!(error.contains("blam_tags::render::Material") && error.contains("blam_tags::shader::Material"), "{error}");
    }

    /// A `[types.X]` rule applied to every module's `X`; one that would
    /// match two types is refused even when neither is generated.
    #[test]
    fn a_type_rule_matching_two_types_is_refused() {
        let krate = synthetic_crate(&[("1", "render", "Region"), ("2", "model", "Region")]);
        let rules = policy(&format!(
            "{OPTIONS}[types.Region]\nstrategy = \"skip\"\nreason = \"r\"\n"
        ));
        let error = Emitter::new(&krate, &rules).err().expect("an ambiguous rule");
        assert!(error.contains("[types.Region]"), "{error}");
    }

    /// A `Result<T>` alias type as rustdoc writes it at a use site.
    fn one_arg_result(written: &str, id: &str) -> Value {
        serde_json::json!({ "resolved_path": { "path": written, "id": id, "args": { "angle_bracketed": {
            "args": [{ "type": { "primitive": "u32" } }], "constraints": [] } } } })
    }

    /// Every one-argument `Result` alias was taken for `io::Result` and raised
    /// `OSError`; `anyhow::Result` (written bare after a `use`, too) raises
    /// the catch-all, and a crate-local alias raises the error it names.
    #[test]
    fn a_one_argument_result_raises_the_error_its_alias_names() {
        let mut krate = synthetic_crate(&[("9", "file", "ReadError")]);
        krate.paths.insert("1".into(), serde_json::json!({ "path": ["core", "io", "error", "Result"], "kind": "type_alias", "crate_id": 2 }));
        krate.paths.insert("2".into(), serde_json::json!({ "path": ["anyhow", "Result"], "kind": "type_alias", "crate_id": 54 }));
        krate.index.insert("3".into(), serde_json::json!({ "name": "Result", "inner": { "type_alias": { "type": {
            "resolved_path": { "path": "std::result::Result", "id": "4", "args": { "angle_bracketed": { "args": [
                { "type": { "generic": "T" } },
                { "type": { "resolved_path": { "path": "ReadError", "id": "9" } } },
            ], "constraints": [] } } } } } } }));
        let exception = |ty: &Value| {
            let (_, err) = split_result(&krate, ty).expect("a Result");
            Emitter::exception_for(&err).0
        };
        assert_eq!(exception(&one_arg_result("io::Result", "1")), "pyo3::exceptions::PyOSError");
        assert_eq!(exception(&one_arg_result("std::io::Result", "1")), "pyo3::exceptions::PyOSError");
        assert_eq!(exception(&one_arg_result("Result", "2")), "crate::errors::BlamTagsError");
        assert_eq!(exception(&one_arg_result("anyhow::Result", "2")), "crate::errors::BlamTagsError");
        assert_eq!(exception(&one_arg_result("Result", "3")), "crate::errors::ReadError");
        // An alias rustdoc has no path for falls back to what was written.
        assert_eq!(exception(&one_arg_result("io::Result", "77")), "pyo3::exceptions::PyOSError");
        assert_eq!(exception(&one_arg_result("Result", "77")), "crate::errors::BlamTagsError");
    }

    /// An `unsafe fn` was emitted as a plain call and an `async fn` as if its
    /// future were the value; both now skip with a reason.
    #[test]
    fn unsafe_and_async_functions_are_skipped_with_a_reason() {
        let header = |is_unsafe: bool, is_async: bool| {
            serde_json::json!({ "header": { "is_const": false, "is_unsafe": is_unsafe, "is_async": is_async, "abi": "Rust" } })
        };
        assert!(unbindable_header(&header(true, false)).is_some_and(|why| why.contains("unsafe")));
        assert!(unbindable_header(&header(false, true)).is_some_and(|why| why.contains("async")));
        assert_eq!(unbindable_header(&header(false, false)), None);
        let krate = synthetic_crate(&[]);
        let rules = policy(OPTIONS);
        let emitter = Emitter::new(&krate, &rules).expect("an empty crate");
        let function = serde_json::json!({ "name": "f", "inner": { "function": {
            "header": { "is_const": false, "is_unsafe": true, "is_async": false, "abi": "Rust" },
            "sig": { "inputs": [], "output": null }, "generics": { "params": [], "where_predicates": [] } } } });
        let why = emitter.emit_function(&function, "f", "f", "blam_tags::math::f").expect_err("skipped");
        assert!(why.contains("unsafe"), "{why}");
    }

    /// A `&mut self` method on a mirror enum emitted `fn name(&mut self)` on a
    /// frozen class and mutated a temporary; it is skipped with a reason, and
    /// the same method on a newtype wrapper still binds.
    #[test]
    fn a_mutating_method_on_a_mirror_enum_is_skipped() {
        let krate = synthetic_crate(&[]);
        let rules = policy(OPTIONS);
        let emitter = Emitter::new(&krate, &rules).expect("an empty crate");
        let method = serde_json::json!({ "name": "bump", "inner": { "function": {
            "header": { "is_const": false, "is_unsafe": false, "is_async": false, "abi": "Rust" },
            "sig": { "inputs": [["self", { "borrowed_ref": { "is_mutable": true, "type": { "generic": "Self" } } }]], "output": null },
            "generics": { "params": [], "where_predicates": [] } } } });
        let enumeration = Target { is_enum: true, wrapper: "PyGame".into(), py_name: "Game".into(), ..Target::default() };
        let why = emitter
            .emit_method(&method, &enumeration, "blam_tags::game::Game", false, &BTreeSet::new())
            .expect_err("skipped");
        assert!(why.contains("mirror enum"), "{why}");
        let newtype = Target { wrapper: "PyPoint".into(), py_name: "Point".into(), ..Target::default() };
        let (code, _, _) = emitter
            .emit_method(&method, &newtype, "blam_tags::math::Point", false, &BTreeSet::new())
            .expect("a newtype's mutating method binds");
        assert!(code.contains("fn bump(&mut self)"), "{code}");
    }

    /// The same name in two skipped modules with no rule is no collision:
    /// neither reaches the registry and no rule names them.
    #[test]
    fn one_name_in_skipped_modules_is_allowed() {
        let krate = synthetic_crate(&[("1", "render", "Region"), ("2", "model", "Region"), ("3", "math", "Point")]);
        let rules = policy(&format!("{OPTIONS}[module.math]\nstrategy = \"auto\"\n"));
        assert!(Emitter::new(&krate, &rules).is_ok());
    }

    fn bytes(len: Option<usize>) -> Mapped {
        Mapped::Seq(Box::new(Mapped::Prim("u8".to_owned())), len)
    }

    /// PyO3 hands a `Vec<u8>` or `[u8; N]` back to Python as `bytes`, so the
    /// stubs said `list[int]` for values that are not lists; going in, either
    /// form is accepted.
    #[test]
    fn byte_sequences_are_bytes_out_and_bytes_or_lists_in() {
        assert_eq!(bytes(None).py_type(), "bytes");
        assert_eq!(bytes(Some(36)).py_type(), "bytes");
        assert_eq!(bytes(None).py_param_type(), "bytes | list[int]");
        assert_eq!(Mapped::Ref(Box::new(bytes(None))).py_param_type(), "bytes | list[int]");
        assert_eq!(Mapped::Opt(Box::new(bytes(None))).py_type(), "bytes | None");
        let words = Mapped::Seq(Box::new(Mapped::Prim("u16".to_owned())), None);
        assert_eq!(words.py_type(), "list[int]");
        assert_eq!(words.py_param_type(), "list[int]");
    }

    /// A byte parameter came in as a `Vec<u8>`, which PyO3 fills one Python
    /// int at a time; a `Cow<[u8]>` borrows a `bytes` buffer instead. Only
    /// `u8` sequences change, and only going in.
    #[test]
    fn byte_parameters_borrow_the_bytes_buffer() {
        let cow = "std::borrow::Cow<'_, [u8]>";
        assert_eq!(bytes(None).param_sig(), cow);
        assert_eq!(bytes(None).param_to_native("p"), "p.into_owned()");
        assert_eq!(bytes(Some(36)).param_sig(), cow);
        assert_eq!(bytes(Some(36)).param_to_native("p"), "__seq_to_array::<_, 36>(p.into_owned())?");
        let slice = Mapped::Ref(Box::new(bytes(None)));
        assert_eq!(slice.param_sig(), cow);
        assert_eq!(slice.param_to_native("p"), "&*p");
        assert_eq!(bytes(None).rust_sig(), "Vec<u8>");
        let words = Mapped::Seq(Box::new(Mapped::Prim("u16".to_owned())), None);
        assert_eq!(words.param_sig(), "Vec<u16>");
        assert_eq!(words.param_to_native("p"), "p");
        let maybe = Mapped::Opt(Box::new(bytes(None)));
        assert_eq!(maybe.param_sig(), "Option<Vec<u8>>");
    }

    /// The Clone guards looked only at a bare wrapper; one nested in an
    /// `Option`, `Vec`, tuple or borrow has to be seen too.
    #[test]
    fn wrappers_are_found_at_any_depth() {
        let file = || Mapped::Wrapper("PyTagFile".to_owned());
        let nested = Mapped::Tup(vec![
            Mapped::Opt(Box::new(file())),
            Mapped::Seq(Box::new(Mapped::Ref(Box::new(file()))), None),
            Mapped::Prim("u8".to_owned()),
        ]);
        assert_eq!(nested.wrappers(), ["PyTagFile", "PyTagFile"]);
        let mirror = Mapped::EnumWrapper { wrapper: "PyGame".to_owned(), rust_path: "Game".to_owned() };
        assert!(Mapped::Opt(Box::new(mirror)).wrappers().is_empty());
    }

    /// Link brackets go, the code span stays, and an explicit link target is
    /// left alone.
    #[test]
    fn intra_doc_links_lose_their_brackets() {
        assert_eq!(strip_intra_doc_links("see [`Self::reset`] and [`read_u16`]."), "see `Self::reset` and `read_u16`.");
        assert_eq!(strip_intra_doc_links("[`x`](https://e.com) [`y`][z]"), "[`x`](https://e.com) [`y`][z]");
        assert_eq!(strip_intra_doc_links("an [`unclosed"), "an [`unclosed");
        assert_eq!(strip_intra_doc_links("plain [text]"), "plain [text]");
    }

    /// A backslash, a `"""` or a closing quote would break the literal.
    #[test]
    fn docstrings_are_escaped() {
        assert_eq!(py_docstring(r"objects\characters"), r#""""objects\\characters""""#);
        assert_eq!(py_docstring(r#"a """ b"#), r#""""a \"\"\" b""""#);
        assert_eq!(py_docstring(r#"say "hi""#), r#""""say "hi\"""""#);
    }

    /// `Option<&str>`, an `Option` of a fallible conversion and `&[&str]`
    /// each need their own conversion, or the generated call does not compile.
    #[test]
    fn borrowed_and_fallible_parameters_convert() {
        let opt_str = Mapped::Opt(Box::new(Mapped::Str(StrKind::Borrowed)));
        assert_eq!(opt_str.to_native("a"), "a.as_deref()");
        let array = Mapped::Seq(Box::new(Mapped::Prim("f32".to_owned())), Some(3));
        let opt_array = Mapped::Opt(Box::new(array));
        assert_eq!(
            opt_array.to_native("a"),
            "a.map(|v| -> PyResult<_> { Ok(__seq_to_array::<_, 3>(v)?) }).transpose()?"
        );
        let strs = Mapped::Ref(Box::new(Mapped::Seq(Box::new(Mapped::Str(StrKind::Borrowed)), None)));
        assert_eq!(strs.to_native("a"), "&a.iter().map(String::as_str).collect::<Vec<_>>()");
    }

    /// A Python keyword gets a trailing underscore; anything else is kept.
    #[test]
    fn python_keywords_are_renamed() {
        assert_eq!(sanitize_py_ident("from"), "from_");
        assert_eq!(sanitize_py_ident("None"), "None_");
        assert_eq!(sanitize_py_ident("value"), "value");
    }

    /// A dump of one crate: a root module `0` holding the public module
    /// `module` (`1`), which holds the public struct `name` (`2`) with one
    /// inherent impl (`3`). Every dump numbers its ids the same way.
    pub(crate) fn one_struct_dump(krate: &str, module: &str, name: &str) -> Value {
        serde_json::json!({
            "format_version": crate::rdoc::EXPECTED_FORMAT_VERSION,
            "root": 0,
            "index": {
                "0": { "name": krate, "visibility": "public", "inner": { "module": { "items": [1] } } },
                "1": { "name": module, "visibility": "public", "inner": { "module": { "items": [2] } } },
                "2": { "name": name, "visibility": "public", "docs": "",
                       "inner": { "struct": { "kind": "unit", "generics": { "params": [] }, "impls": [3] } } },
                "3": { "name": null, "visibility": "default",
                       "inner": { "impl": { "for": { "resolved_path": { "path": name, "id": 2 } }, "items": [] } } },
            },
            "paths": {
                "1": { "path": [krate, module], "kind": "module", "crate_id": 0 },
                "2": { "path": [krate, module, name], "kind": "struct", "crate_id": 0 },
            },
        })
    }

    /// The engine's and the core's dumps both use id `2`; merged, both
    /// survive, each knows its own module, and a core item is written
    /// through the engine's re-export.
    #[test]
    fn two_dumps_merge_without_colliding() {
        let krate = Crate::from_dumps(vec![
            ("engine".to_owned(), one_struct_dump("blam_tags", "models", "Variant")),
            ("core".to_owned(), one_struct_dump("blam_tags_core", "math", "Point")),
        ])
        .expect("merged");
        let mut structs: Vec<&String> = krate.ids_of_kind("struct").collect();
        structs.sort();
        assert_eq!(structs, ["2", "c1_2"]);
        assert_eq!(krate.module_path("2").as_deref(), Some("models"));
        assert_eq!(krate.module_path("c1_2").as_deref(), Some("math"));
        assert_eq!(krate.public_top_modules(), ["math", "models"]);
        assert_eq!(qualified_path(&krate, "blam_tags", "c1_2"), "blam_tags::math::Point");
        // The core struct's impl list and its impl's `for` were prefixed too.
        assert_eq!(krate.item("c1_2").unwrap()["inner"]["struct"]["impls"][0], "c1_3");
        let impls = krate.impls_by_type();
        assert_eq!(impls.get("c1_2").map(Vec::len), Some(1));
        assert_eq!(impls.get("2").map(Vec::len), Some(1));

        let rules = policy(&format!("{OPTIONS}[module.models]\nstrategy = \"auto\"\n[module.math]\nstrategy = \"auto\"\n"));
        let rs = Emitter::new(&krate, &rules).expect("emitter").run().expect("emitted").rs;
        assert!(rs.contains("blam_tags::math::Point") && rs.contains("blam_tags::models::Variant"), "{rs}");
    }

    /// Nested keys override their ancestor; the type's module path decides.
    #[test]
    fn a_nested_module_key_overrides_its_ancestor() {
        // `synthetic_crate` writes the module as one path segment, which
        // `module_path` and `qualified_path` join back the same.
        let krate = synthetic_crate(&[("1", "tag_files::tag_fields", "Field"), ("2", "tag_files::tag_groups", "Group")]);
        let rules = policy(&format!(
            "{OPTIONS}[module.tag_files]\nstrategy = \"skip\"\nreason = \"internals\"\n\
             [module.\"tag_files::tag_fields\"]\nstrategy = \"auto\"\n"
        ));
        let Output { rs, coverage, .. } = Emitter::new(&krate, &rules).expect("emitter").run().expect("emitted");
        assert!(rs.contains("blam_tags::tag_files::tag_fields::Field"), "{rs}");
        assert!(!rs.contains("Group"), "{rs}");
        assert!(coverage.contains("`tag_files::tag_groups::Group` — internals"), "{coverage}");
    }

    /// `use crate::manual::*;` is always used, so it carries no allow; the
    /// generated file is checked under `-D warnings`.
    #[test]
    fn the_header_does_not_allow_unused_imports() {
        let (mut rs, mut pyi) = (String::new(), String::new());
        header(&mut rs, &mut pyi, "blam_tags");
        assert!(rs.contains("use crate::manual::*;"), "{rs}");
        assert!(!rs.contains("unused_imports"), "{rs}");
    }

    /// A free function in `blam_tags::math::<module>` named `name`, with id `id`.
    fn add_function(krate: &mut Crate, id: &str, module: &str, name: &str, attrs: &Value) {
        krate.index.insert(id.to_owned(), serde_json::json!({
            "name": name, "visibility": "public", "docs": "", "attrs": attrs,
            "inner": { "function": { "sig": { "inputs": [], "output": null }, "generics": { "params": [] }, "header": {} } },
        }));
        let mut path: Vec<&str> = vec!["blam_tags"];
        path.extend(module.split("::"));
        path.push(name);
        krate.paths.insert(id.to_owned(), serde_json::json!({ "path": path, "kind": "function", "crate_id": 0 }));
    }

    /// Halo 2's and Halo 3's evaluators share a name but not a module: both
    /// bind, each in the Python submodule its Rust module names.
    #[test]
    fn functions_of_one_name_in_two_modules_both_bind() {
        let mut krate = synthetic_crate(&[]);
        add_function(&mut krate, "1", "math::periodic_functions", "evaluate", &serde_json::json!([]));
        add_function(&mut krate, "2", "math::periodic_functions_halo2", "evaluate", &serde_json::json!([]));
        let rules = policy(&format!("{OPTIONS}[module.math]\nstrategy = \"auto\"\n"));
        let out = Emitter::new(&krate, &rules).expect("emitter").run().expect("emitted");
        for module in ["periodic_functions", "periodic_functions_halo2"] {
            let ident = format!("math_{module}_evaluate");
            assert!(out.rs.contains(&format!("#[pyfunction(name = \"evaluate\")]\npub fn {ident}()")), "{}", out.rs);
            assert!(out.rs.contains(&format!("PyModule::new(m.py(), \"blam_tags.math.{module}\")")), "{}", out.rs);
            assert!(out.rs.contains(&format!("wrap_pyfunction!({ident}, &m2)")), "{}", out.rs);
            assert!(out.rs.contains(&format!("set_item(\"blam_tags.math.{module}\", &m2)")), "{}", out.rs);
            assert!(out.stubs[&format!("math/{module}.pyi")].contains("def evaluate() -> None"), "{:?}", out.stubs);
        }
        assert!(out.rs.contains("m.add(\"math\", &m1)?;"), "{}", out.rs);
        assert!(out.stubs["math/__init__.pyi"].contains("from . import periodic_functions as periodic_functions"), "{:?}", out.stubs);
        assert!(out.pyi.contains("from . import math as math"), "{}", out.pyi);
        assert!(out.coverage.contains("`blam_tags.math.periodic_functions_halo2.evaluate` ← `blam_tags::math::periodic_functions_halo2::evaluate`"), "{}", out.coverage);
    }

    /// Two functions that would take one name in one Python module are
    /// refused, naming both.
    #[test]
    fn two_functions_of_one_name_in_one_python_module_are_refused() {
        let mut krate = synthetic_crate(&[]);
        add_function(&mut krate, "1", "math::periodic_functions", "evaluate", &serde_json::json!([]));
        add_function(&mut krate, "2", "math::periodic_functions", "evaluate", &serde_json::json!([]));
        krate.paths.get_mut("2").unwrap()["path"] = serde_json::json!(["blam_tags_core", "math", "periodic_functions", "evaluate"]);
        let rules = policy(&format!("{OPTIONS}[module.math]\nstrategy = \"auto\"\n"));
        let error = Emitter::new(&krate, &rules).expect("emitter").run().expect_err("a collision");
        assert!(error.contains("`blam_tags.math.periodic_functions`"), "{error}");
    }

    /// A function re-exported at a crate root goes at the top of the
    /// extension; one that is only in its module goes in that submodule.
    #[test]
    fn a_function_goes_where_its_shortest_public_path_is() {
        let dump = serde_json::json!({
            "format_version": crate::rdoc::EXPECTED_FORMAT_VERSION,
            "root": 0,
            "index": {
                "0": { "name": "blam_tags", "visibility": "public", "inner": { "module": { "items": [1, 4] } } },
                "1": { "name": "tags", "visibility": "public", "inner": { "module": { "items": [2, 3] } } },
                "2": { "name": "format", "visibility": "public", "docs": "", "attrs": [],
                       "inner": { "function": { "sig": { "inputs": [], "output": null }, "generics": { "params": [] }, "header": {} } } },
                "3": { "name": "parse", "visibility": "public", "docs": "", "attrs": [],
                       "inner": { "function": { "sig": { "inputs": [], "output": null }, "generics": { "params": [] }, "header": {} } } },
                "4": { "name": null, "visibility": "public",
                       "inner": { "use": { "source": "tags::format", "name": "format", "id": 2, "is_glob": false } } },
            },
            "paths": {
                "1": { "path": ["blam_tags", "tags"], "kind": "module", "crate_id": 0 },
                "2": { "path": ["blam_tags", "tags", "format"], "kind": "function", "crate_id": 0 },
                "3": { "path": ["blam_tags", "tags", "parse"], "kind": "function", "crate_id": 0 },
            },
        });
        let krate = Crate::from_dumps(vec![("engine".to_owned(), dump)]).expect("indexed");
        let rules = policy(&format!("{OPTIONS}[module.tags]\nstrategy = \"auto\"\n"));
        let out = Emitter::new(&krate, &rules).expect("emitter").run().expect("emitted");
        assert!(out.rs.contains("#[pyfunction]\npub fn format()"), "{}", out.rs);
        assert!(out.rs.contains("m.add_function(pyo3::wrap_pyfunction!(format, m)?)?;"), "{}", out.rs);
        assert!(out.rs.contains("#[pyfunction(name = \"parse\")]\npub fn tags_parse()"), "{}", out.rs);
        assert_eq!(out.stubs.keys().collect::<Vec<_>>(), ["tags.pyi"]);
    }

    /// A function or class behind an engine feature is compiled under the
    /// wheel feature that turns it on: a gated class in a module of its own,
    /// its registration and its submodule under the same `cfg`. A feature no
    /// wheel feature enables skips the item with its reason.
    #[test]
    fn feature_gated_items_carry_the_wheels_cfg() {
        let gate = |feature: &str| serde_json::json!([{ "other": format!(
            "#[attr = CfgTrace([NameValue {{ name: \"feature\", value: Some(\"{feature}\"), span: src/lib.rs:1:1: 1:2 (#0) }}])]"
        ) }]);
        let mut krate = synthetic_crate(&[("1", "store", "Container")]);
        krate.index.get_mut("1").unwrap()["attrs"] = gate("iostore");
        add_function(&mut krate, "2", "store::scan", "count", &gate("iostore"));
        add_function(&mut krate, "3", "store::scan", "other", &gate("halo5"));
        let rules = policy(&format!("{OPTIONS}[module.store]\nstrategy = \"auto\"\n"));
        let features = FeatureMap::from([(("blam_tags".to_owned(), "iostore".to_owned()), "iostore".to_owned())]);
        let out = Emitter::with_features(&krate, &rules, features).expect("emitter").run().expect("emitted");
        assert!(out.rs.contains("#[cfg(feature = \"iostore\")]\nmod gated_pycontainer {\nuse super::*;"), "{}", out.rs);
        assert!(out.rs.contains("#[cfg(feature = \"iostore\")]\npub use gated_pycontainer::*;"), "{}", out.rs);
        assert!(out.rs.contains("    #[cfg(feature = \"iostore\")]\n    m.add_class::<PyContainer>()?;"), "{}", out.rs);
        assert!(out.rs.contains("#[cfg(feature = \"iostore\")]\n#[pyfunction(name = \"count\")]"), "{}", out.rs);
        // The submodule holds only gated functions, so it is gated whole.
        assert!(out.rs.contains("    #[cfg(feature = \"iostore\")]\n    {\n        let m1 = PyModule::new(m.py(), \"blam_tags.store\")?;"), "{}", out.rs);
        assert!(out.coverage.contains("`store::scan::other` — behind `blam_tags`'s `halo5` feature, which no blam-tags-py feature enables"), "{}", out.coverage);
    }

    /// Only plain `feature = "…"` cfgs can be repeated in generated code.
    #[test]
    fn cfg_attributes_parse() {
        let attr = |text: &str| serde_json::json!({ "attrs": [{ "other": text }] });
        assert_eq!(
            item_cfg_features(&attr("#[attr = CfgTrace([NameValue { name: \"feature\", value: Some(\"audio\"), span: a.rs:1:1: 1:2 (#0) }])]")),
            Ok(vec!["audio".to_owned()])
        );
        assert!(item_cfg_features(&attr("#[attr = CfgTrace([Any([NameValue { name: \"feature\", value: Some(\"a\"), span: x }, NameValue { name: \"test\", value: None, span: y }], z)])]")).is_err());
        assert!(item_cfg_features(&attr("#[attr = CfgTrace([NameValue { name: \"target_os\", value: Some(\"macos\"), span: a }])]")).is_err());
        assert_eq!(item_cfg_features(&attr("#[must_use]")), Ok(vec![]));
    }

    /// A pattern parameter gets a positional name, and a `&mut` parameter
    /// skips the function with its reason.
    #[test]
    fn pattern_and_mut_parameters() {
        assert!(is_plain_ident("value") && is_plain_ident("_unused"));
        assert!(!is_plain_ident("[x, y, z]") && !is_plain_ident("_") && !is_plain_ident("(a, b)"));

        let krate = synthetic_crate(&[]);
        let rules = policy(OPTIONS);
        let emitter = Emitter::new(&krate, &rules).expect("emitter");
        let f32x3 = serde_json::json!({ "array": { "type": { "primitive": "f32" }, "len": "3" } });
        let pattern = [serde_json::json!(["[x, y, z]", f32x3])];
        let lowered = emitter
            .lower_signature(pattern.iter(), &Value::Null, &Target::default(), &BTreeMap::new())
            .expect("lowered");
        assert_eq!(lowered.args, ["arg0: Vec<f32>"]);
        let out = [serde_json::json!(["out", { "borrowed_ref": { "is_mutable": true, "type": f32x3 } }])];
        let why = emitter
            .lower_signature(out.iter(), &Value::Null, &Target::default(), &BTreeMap::new())
            .err()
            .expect("skipped");
        assert!(why.contains("`out` is `&mut`"), "{why}");
    }
}
