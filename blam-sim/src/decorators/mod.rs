//! Decorators: the tools' bake of a scenario's decorator placements into
//! each BSP's groups and instance buffers, lit in place (Ares `decorators/`,
//! MCC `tool.exe`).

pub mod decorator_bake;
pub mod decorator_build_odst;
pub mod decorator_bake_reach;
pub mod decorators_halo2;
pub mod decorator_tag_definitions;
pub mod decorator_tag_definitions_halo2;
pub mod decorator_placement;
pub mod decorator_placement_reach;
pub mod decorator_set_model;
pub mod decorator_set_patch;
pub mod decorator_lod_reach;
pub mod decorator_bake_halo4;
pub mod decorator_draw;
pub mod decorator_draw_halo4;
pub mod decorators_halo4;

use std::sync::Mutex;
use std::sync::atomic::{AtomicUsize, Ordering};

/// `f` over `items`, in their order, on up to `threads` threads (0: the
/// machine's parallelism). The games light their placements one after
/// another on one thread; each placement's light reads only the level and
/// its own bytes, so spreading them over threads changes no result.
pub(crate) fn par_map<T: Sync, R: Send>(items: &[T], threads: usize, f: impl Fn(&T) -> R + Sync) -> Vec<R> {
    const CHUNK: usize = 64;
    let threads = if threads == 0 { std::thread::available_parallelism().map_or(1, |n| n.get()) } else { threads };
    let threads = threads.min(items.len().div_ceil(CHUNK));
    if threads <= 1 {
        return items.iter().map(f).collect();
    }
    let next = AtomicUsize::new(0);
    let done: Mutex<Vec<(usize, Vec<R>)>> = Mutex::new(Vec::new());
    std::thread::scope(|s| {
        for _ in 0..threads {
            s.spawn(|| {
                loop {
                    let start = next.fetch_add(CHUNK, Ordering::Relaxed);
                    if start >= items.len() {
                        break;
                    }
                    let out: Vec<R> = items[start..(start + CHUNK).min(items.len())].iter().map(&f).collect();
                    done.lock().expect("decorator light results").push((start, out));
                }
            });
        }
    });
    let mut done = done.into_inner().expect("decorator light results");
    done.sort_unstable_by_key(|(start, _)| *start);
    done.into_iter().flat_map(|(_, out)| out).collect()
}

#[cfg(test)]
mod tests {
    #[test]
    fn par_map_keeps_the_order() {
        let items: Vec<u32> = (0..1000).collect();
        let serial: Vec<u64> = items.iter().map(|x| u64::from(*x) * 3).collect();
        for threads in [0, 1, 2, 7] {
            assert_eq!(super::par_map(&items, threads, |x| u64::from(*x) * 3), serial, "{threads} threads");
        }
    }
}
