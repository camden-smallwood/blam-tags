//! Atomics and barriers of a compute stage.
//!
//! naga reads neither from GLSL: it has no `atomicAdd`, none of the
//! `memoryBarrier` functions, and its `barrier()` asks for subgroups. Its
//! module and its WGSL have both. So the emitter writes a call of a marker
//! function for each ([`Atomic::marker`], [`barrier_marker`]), and [`finished`]
//! puts the real thing in their place on naga's module and hands the stage on
//! as WGSL. A stage without a marker stays GLSL.

use std::panic::{AssertUnwindSafe, catch_unwind};

use naga::valid::{Capabilities, ModuleInfo, ValidationFlags, Validator};
use naga::{
    Arena, AtomicFunction, Barrier, Block, Expression, Function, GlobalVariable, Handle, Literal, Module, PredeclaredType, Range, Scalar, ShaderStage,
    Span, Statement, Type, TypeInner,
};

const ATOMIC: &str = "hlsl_atomic_";
const BARRIER: &str = "hlsl_barrier_";

/// What an `Interlocked` intrinsic does to a word.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum Atomic {
    Add,
    And,
    Or,
    Xor,
    /// The words compare as unsigned numbers.
    Min,
    Max,
    Exchange,
    /// WGSL's may fail though the word is the wanted one, so its marker also
    /// says whether it wrote.
    CompareExchange,
}

impl Atomic {
    const ALL: [Self; 8] = [Self::Add, Self::And, Self::Or, Self::Xor, Self::Min, Self::Max, Self::Exchange, Self::CompareExchange];

    pub(super) fn of(intrinsic: &str) -> Option<Self> {
        Some(match intrinsic.strip_prefix("Interlocked")? {
            "Add" => Self::Add,
            "And" => Self::And,
            "Or" => Self::Or,
            "Xor" => Self::Xor,
            "Min" => Self::Min,
            "Max" => Self::Max,
            "Exchange" => Self::Exchange,
            "CompareExchange" | "CompareStore" => Self::CompareExchange,
            _ => return None,
        })
    }

    /// How many values the intrinsic takes after its destination.
    pub(super) fn values(self) -> usize {
        if self == Self::CompareExchange { 2 } else { 1 }
    }

    /// Its name in a marker's; no `_`, for the buffer's name follows one.
    fn word(self) -> &'static str {
        match self {
            Self::Add => "add",
            Self::And => "and",
            Self::Or => "or",
            Self::Xor => "xor",
            Self::Min => "min",
            Self::Max => "max",
            Self::Exchange => "exchange",
            Self::CompareExchange => "compare",
        }
    }

    /// The name and the text of the function that stands for it on word `w` of
    /// `buffer`. It gives the word as it was; [`Self::CompareExchange`] adds 1
    /// if it wrote, 0 if not. The body is only there for the text to parse.
    pub(super) fn marker(self, buffer: &str) -> (String, String) {
        let name = format!("{ATOMIC}{}_{buffer}", self.word());
        let text = if self == Self::CompareExchange {
            format!("uvec2 {name}(int w, uint c, uint v) {{\n    return uvec2(c, v);\n}}\n")
        } else {
            format!("uint {name}(int w, uint v) {{\n    return v;\n}}\n")
        };
        (name, text)
    }

    /// `compare`: what [`Self::CompareExchange`] compares the word with.
    fn function(self, compare: Option<Handle<Expression>>) -> AtomicFunction {
        match self {
            Self::Add => AtomicFunction::Add,
            Self::And => AtomicFunction::And,
            Self::Or => AtomicFunction::InclusiveOr,
            Self::Xor => AtomicFunction::ExclusiveOr,
            Self::Min => AtomicFunction::Min,
            Self::Max => AtomicFunction::Max,
            Self::Exchange | Self::CompareExchange => AtomicFunction::Exchange { compare },
        }
    }
}

/// The name and the text of the function that stands for a barrier at which the
/// thread group waits. `None`: `intrinsic` is none.
pub(super) fn barrier_marker(intrinsic: &str) -> Option<(String, String)> {
    let memory = match intrinsic {
        "AllMemoryBarrierWithGroupSync" => "all",
        "DeviceMemoryBarrierWithGroupSync" => "device",
        "GroupMemoryBarrierWithGroupSync" => "group",
        _ => return None,
    };
    let name = format!("{BARRIER}{memory}");
    let text = format!("void {name}() {{\n}}\n");
    Some((name, text))
}

/// A compute stage's GLSL as WGSL, with what its markers stand for. `None`: it
/// has no marker, and its GLSL is good as it is.
pub(crate) fn finished(source: &str) -> Result<Option<String>, String> {
    if !source.contains(ATOMIC) && !source.contains(BARRIER) {
        return Ok(None);
    }
    // naga panics on some texts it does not take.
    catch_unwind(AssertUnwindSafe(|| as_wgsl(source))).unwrap_or_else(|_| Err("naga panicked".to_owned())).map(Some)
}

fn as_wgsl(source: &str) -> Result<String, String> {
    let options = naga::front::glsl::Options::from(ShaderStage::Compute);
    let mut module = naga::front::glsl::Frontend::default().parse(&options, source).map_err(|errors| errors.emit_to_string(source))?;
    let markers: Vec<(Handle<Function>, String)> = module
        .functions
        .iter()
        .filter_map(|(function, known)| Some((function, known.name.clone()?)))
        .filter(|(_, name)| name.starts_with(ATOMIC) || name.starts_with(BARRIER))
        .collect();
    for (marker, name) in markers {
        let (expressions, body) = match name.strip_prefix(BARRIER) {
            Some(memory) => (Arena::new(), barrier_body(memory)?),
            None => atomic_body(&mut module, marker, &name)?,
        };
        let marker = &mut module.functions[marker];
        *marker = Function {
            name: marker.name.take(),
            arguments: std::mem::take(&mut marker.arguments),
            result: marker.result.take(),
            expressions,
            body,
            ..Function::default()
        };
    }
    let info = validated(&module, source)?;
    let text = naga::back::wgsl::write_string(&module, &info, naga::back::wgsl::WriterFlags::empty()).map_err(|error| error.to_string())?;
    let read = naga::front::wgsl::parse_str(&text).map_err(|error| error.emit_to_string(&text))?;
    validated(&read, &text)?;
    // WGSL has layout rules of its own, and the writer does not say where they
    // differ from the module's.
    if layouts(&read) != layouts(&module) {
        return Err("a buffer or a block has another layout in WGSL".to_owned());
    }
    Ok(text)
}

fn validated(module: &Module, source: &str) -> Result<ModuleInfo, String> {
    Validator::new(ValidationFlags::all(), Capabilities::all()).validate(module).map_err(|error| error.emit_to_string(source))
}

fn barrier_body(memory: &str) -> Result<Block, String> {
    // A stage of ours writes no texture, so buffers are all of the device's
    // memory.
    let memory = match memory {
        "all" => Barrier::STORAGE | Barrier::WORK_GROUP,
        "device" => Barrier::STORAGE,
        "group" => Barrier::WORK_GROUP,
        other => return Err(format!("no barrier {other}")),
    };
    Ok(Block::from_vec(vec![Statement::ControlBarrier(memory), Statement::Return { value: None }]))
}

/// What the function `marker`, called `name`, does. Its buffer's words become
/// atomic, by which every other read and write of them becomes one too.
fn atomic_body(module: &mut Module, marker: Handle<Function>, name: &str) -> Result<(Arena<Expression>, Block), String> {
    let unknown = || format!("no atomic {name}");
    let (word, buffer) = name.strip_prefix(ATOMIC).and_then(|rest| rest.split_once('_')).ok_or_else(unknown)?;
    let atomic = Atomic::ALL.into_iter().find(|atomic| atomic.word() == word).ok_or_else(unknown)?;
    let given = module.functions[marker].result.as_ref().map(|result| result.ty).ok_or_else(unknown)?;
    let buffer = with_atomic_words(module, buffer)?;
    let compares = atomic == Atomic::CompareExchange;
    let result_type = if compares { module.generate_predeclared_type(PredeclaredType::AtomicCompareExchangeWeakResult(Scalar::U32)) } else { given };

    let mut expressions = Arena::new();
    let mut add = |expression| expressions.append(expression, Span::default());
    let buffer = add(Expression::GlobalVariable(buffer));
    let index = add(Expression::FunctionArgument(0));
    let compare = compares.then(|| add(Expression::FunctionArgument(1)));
    let value = add(Expression::FunctionArgument(if compares { 2 } else { 1 }));
    let words = add(Expression::AccessIndex { base: buffer, index: 0 });
    let pointer = add(Expression::Access { base: words, index });
    let result = add(Expression::AtomicResult { ty: result_type, comparison: compares });
    let mut statements = vec![
        Statement::Emit(Range::new_from_bounds(words, pointer)),
        Statement::Atomic { pointer, fun: atomic.function(compare), value, result: Some(result) },
    ];
    let returned = if compares {
        let accept = add(Expression::Literal(Literal::U32(1)));
        let reject = add(Expression::Literal(Literal::U32(0)));
        let was = add(Expression::AccessIndex { base: result, index: 0 });
        let condition = add(Expression::AccessIndex { base: result, index: 1 });
        let wrote = add(Expression::Select { condition, accept, reject });
        let both = add(Expression::Compose { ty: given, components: vec![was, wrote] });
        statements.push(Statement::Emit(Range::new_from_bounds(was, both)));
        both
    } else {
        result
    };
    statements.push(Statement::Return { value: Some(returned) });
    Ok((expressions, Block::from_vec(statements)))
}

/// The buffer `name`, its words atomic.
fn with_atomic_words(module: &mut Module, name: &str) -> Result<Handle<GlobalVariable>, String> {
    let wanted = format!("hlsl_buffer_{name}");
    let is_wanted = |global: &GlobalVariable| module.types[global.ty].name.as_ref() == Some(&wanted);
    let found = module.global_variables.iter().find(|(_, global)| is_wanted(global)).map(|(handle, _)| handle);
    let buffer = found.ok_or_else(|| format!("no buffer {name}"))?;
    let other = || format!("the buffer {name} is no list of words");
    let TypeInner::Struct { mut members, span } = module.types[module.global_variables[buffer].ty].inner.clone() else { return Err(other()) };
    let [words] = &mut members[..] else { return Err(other()) };
    let TypeInner::Array { base, size, stride } = module.types[words.ty].inner else { return Err(other()) };
    if matches!(module.types[base].inner, TypeInner::Atomic(_)) {
        return Ok(buffer);
    }
    let base = module.types.insert(Type { name: None, inner: TypeInner::Atomic(Scalar::U32) }, Span::default());
    words.ty = module.types.insert(Type { name: None, inner: TypeInner::Array { base, size, stride } }, Span::default());
    let block = module.types.insert(Type { name: Some(wanted), inner: TypeInner::Struct { members, span } }, Span::default());
    module.global_variables[buffer].ty = block;
    Ok(buffer)
}

/// Where everything bound has its members and elements, by binding.
fn layouts(module: &Module) -> Vec<((u32, u32), Vec<u32>)> {
    fn places(module: &Module, ty: Handle<Type>, found: &mut Vec<u32>) {
        match &module.types[ty].inner {
            TypeInner::Struct { members, .. } => {
                for member in members {
                    found.push(member.offset);
                    places(module, member.ty, found);
                }
            }
            TypeInner::Array { base, stride, .. } => {
                found.push(*stride);
                places(module, *base, found);
            }
            _ => {}
        }
    }
    let bound = module.global_variables.iter().filter_map(|(_, global)| {
        let place = global.binding.as_ref()?;
        let mut found = Vec::new();
        places(module, global.ty, &mut found);
        Some(((place.group, place.binding), found))
    });
    let mut bound: Vec<_> = bound.collect();
    bound.sort_unstable();
    bound
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::hlsl::emit::{Stage, TranslateOptions, Translated, translate};
    use crate::hlsl::naga_check::{block_disagreement, naga_check_stage};
    use crate::hlsl::parse::parse;
    use crate::hlsl::pre::Preprocessor;
    use crate::stage::StageSource;

    fn translated(source: &str, entry: &str, stage: Stage) -> Result<Translated, String> {
        let mut include = |_: &str, _: &str| None;
        let tokens = Preprocessor::new(&[], &mut include).run(source)?;
        translate(&parse(&tokens)?, entry, stage, &TranslateOptions::default())
    }

    /// The stage as it is handed on: every back end takes it, and its blocks
    /// are where the interface says.
    fn wgsl(source: &str) -> (Translated, String) {
        let done = translated(source, "main_cs", Stage::Compute).unwrap();
        let text = finished(&done.source).unwrap_or_else(|why| panic!("{why}\n{}", done.source)).expect("markers");
        let module = naga_check_stage(&StageSource::Wgsl(text.as_str().into())).unwrap_or_else(|why| panic!("{why}\n{text}"));
        assert_eq!(module.entry_points.iter().map(|entry| entry.name.as_str()).collect::<Vec<_>>(), ["main"]);
        assert_eq!(block_disagreement(&module, &done.interface), None, "{text}");
        (done, text)
    }

    /// As the water's tessellation of Halo 4 and Halo 2 Anniversary counts its
    /// vertices.
    #[test]
    fn a_counter_is_added_to_and_read_atomically() {
        let source = "struct corner { float3 at; float scale; };\n\
            cbuffer c { float4 camera; int offset; int most; };\n\
            StructuredBuffer<corner> given : register(t4); RWStructuredBuffer<corner> made : register(u0); RWBuffer<uint> count : register(u1);\n\
            void put(uint n) { uint first; InterlockedAdd(count[0], 3, first); corner k = given[n + offset]; k.at += camera.xyz; made[first] = k; }\n\
            [numthreads(64, 1, 1)] void main_cs(uint n : SV_DispatchThreadID) {\n\
                if (n == 0) { count[0] = 0; count[1] = 1; }\n\
                AllMemoryBarrierWithGroupSync();\n\
                if (n < most) { put(n); } if (count[0] > 9) { InterlockedMax(count[2], n); }\n\
            }\n";
        let (done, text) = wgsl(source);
        assert!(text.contains("array<atomic<u32>>") && text.contains("array<u32>"), "only the counter's words are atomic\n{text}");
        for call in ["atomicAdd(", "atomicMax(", "atomicStore(", "atomicLoad("] {
            assert!(text.contains(call), "{call}\n{text}");
        }
        assert!(text.contains("storageBarrier();") && text.contains("workgroupBarrier();"), "{text}");
        assert_eq!(done.interface.written.len(), 2, "{:?}", done.interface);
    }

    #[test]
    fn every_atomic_has_its_place() {
        let source = "struct cell { uint first; int second; float third; };\n\
            RWStructuredBuffer<cell> cells : register(u0); RWByteAddressBuffer bytes : register(u1);\n\
            [numthreads(8, 1, 1)] void main_cs(uint n : SV_DispatchThreadID) {\n\
                uint a; int b; float c;\n\
                InterlockedAnd(cells[n].first, 1); InterlockedOr(cells[n].first, 2, a); InterlockedXor(cells[n].first, a, a);\n\
                InterlockedMin(cells[n].second, -1, b); InterlockedMax(cells[n].second, b);\n\
                InterlockedExchange(cells[n].third, 0.5, c); InterlockedCompareExchange(cells[n].first, a, n, a);\n\
                InterlockedCompareStore(cells[n].second, b, 4);\n\
                bytes.InterlockedAdd(n * 4, a, a); bytes.Store(n * 4 + 64, a + asuint(c));\n\
            }\n";
        let (done, text) = wgsl(source);
        for call in ["atomicAnd(", "atomicOr(", "atomicXor(", "atomicExchange(", "atomicCompareExchangeWeak(", "atomicAdd(", "atomicStore("] {
            assert!(text.contains(call), "{call}\n{text}");
        }
        assert!(!text.contains("atomicMin(") && !text.contains("atomicMax("), "the words are unsigned, these numbers are not\n{text}");
        assert!(done.source.contains("min(int(now.x), int(v))") && done.source.contains("max(int(now.x), int(v))"), "{}", done.source);
        assert!(done.source.contains("hlsl_atomic_and_cells((") && done.source.contains(" * 3 + 0, "), "{}", done.source);
    }

    #[test]
    fn a_stage_without_atomics_stays_as_it_is() {
        let source = "RWBuffer<uint> count : register(u0); [numthreads(8, 1, 1)] void main_cs(uint n : SV_DispatchThreadID) { count[n] = n; }\n";
        assert_eq!(finished(&translated(source, "main_cs", Stage::Compute).unwrap().source), Ok(None));
    }

    #[test]
    fn what_cannot_be_done_is_said() {
        let refused = |body: &str| {
            let source = format!(
                "RWStructuredBuffer<float4> cells : register(u0);\n\
                 [numthreads(8, 1, 1)] void main_cs(uint n : SV_DispatchThreadID) {{ uint a = 0; {body} cells[n] = a; }}\n"
            );
            translated(&source, "main_cs", Stage::Compute).map(|done| done.source).unwrap_err()
        };
        assert!(refused("DeviceMemoryBarrier();").contains("DeviceMemoryBarrier"));
        assert!(refused("InterlockedAdd(a, 1);").contains("in no buffer"));
        assert!(refused("InterlockedAdd(cells[n].x, 1);").contains("InterlockedAdd of a Float"));
        assert!(refused("InterlockedCompareStore(cells[n].x, 1);").contains("InterlockedCompareStore"));
        let pixel = "RWBuffer<uint> count : register(u1); float4 main_ps() : SV_Target { InterlockedAdd(count[0], 1); return 0; }\n";
        assert!(translated(pixel, "main_ps", Stage::Pixel).map(|done| done.source).unwrap_err().contains("outside a compute stage"));
    }
}
