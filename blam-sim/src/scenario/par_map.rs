//! A loop's work spread over threads, its results in the order of its items.

use std::sync::Mutex;
use std::sync::atomic::{AtomicUsize, Ordering};

/// `f` over `items` on up to `threads` scoped threads, results in the order
/// of `items`. With 1 no thread is made, 0 stands for as many as the machine
/// runs at once. blam-sim's only thread pool: what `f` works out must depend
/// on its item alone, so the count changes no result.
pub fn par_map<T: Sync, R: Send>(items: &[T], threads: usize, f: impl Fn(&T) -> R + Sync) -> Vec<R> {
    let threads = if threads == 0 { std::thread::available_parallelism().map_or(1, |count| count.get()) } else { threads };
    let threads = threads.min(items.len());
    if threads <= 1 {
        return items.iter().map(f).collect();
    }
    // A few turns per thread: a handful of BSPs go one by one, a hundred
    // thousand placements in batches that keep the counter quiet.
    let chunk = (items.len() / (threads * 8)).clamp(1, 64);
    let next = AtomicUsize::new(0);
    let done: Mutex<Vec<(usize, Vec<R>)>> = Mutex::new(Vec::new());
    std::thread::scope(|scope| {
        for _ in 0..threads {
            scope.spawn(|| {
                loop {
                    let start = next.fetch_add(chunk, Ordering::Relaxed);
                    let Some(rest) = items.get(start..).filter(|rest| !rest.is_empty()) else { break };
                    let out: Vec<R> = rest.iter().take(chunk).map(&f).collect();
                    // A panic in `f` ends the scope with that panic, so a
                    // poisoned lock is never read afterwards.
                    done.lock().unwrap_or_else(|poisoned| poisoned.into_inner()).push((start, out));
                }
            });
        }
    });
    let mut done = done.into_inner().unwrap_or_else(|poisoned| poisoned.into_inner());
    done.sort_unstable_by_key(|(start, _)| *start);
    done.into_iter().flat_map(|(_, out)| out).collect()
}

#[cfg(test)]
mod tests {
    use super::par_map;

    #[test]
    fn results_keep_the_order_of_the_items() {
        for count in [0u32, 1, 5, 1000] {
            let items: Vec<u32> = (0..count).collect();
            let serial: Vec<u64> = items.iter().map(|x| u64::from(*x) * 3).collect();
            for threads in [0, 1, 2, 7] {
                assert_eq!(par_map(&items, threads, |x| u64::from(*x) * 3), serial, "{count} items, {threads} threads");
            }
        }
    }
}
