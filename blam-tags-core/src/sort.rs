//! Bungie's `qsort_elements` (`cseries/sort.cpp`), ported so that a port
//! of tool code which sorts with it lands ties where tool does.
//!
//! It is an unstable quicksort, so elements that compare equal come out
//! in an order that depends on the algorithm and the input order. When
//! tool code goes on to read that order (the point welder takes the first
//! element of a run of equals as its survivor, see `blam_tags::weld`), any
//! other sort, `sort_unstable_by` included, gives a different answer.
//! Halo 3 MCC `tool.exe` has it at `sub_140829850`.
//!
//! [`crt_qsort`] is the other unstable sort the engines use, the C
//! runtime's own `qsort`.

use std::cmp::Ordering;

/// Sort `elements` ascending, where `greater(a, b)` says `a` sorts after
/// `b`. The comparator has the shape tool's comparators have: a boolean
/// "greater than", not an [`std::cmp::Ordering`].
///
/// Runs of at most eight elements are finished by moving the maximum to
/// the end (the first maximum wins); longer runs partition around their
/// middle element, swapped to the front first.
pub fn qsort_elements<T>(elements: &mut [T], mut greater: impl FnMut(&T, &T) -> bool) {
    let n = elements.len();
    if n < 2 {
        return;
    }
    // Inclusive bounds, as the binary keeps them.
    let mut stack: Vec<(usize, usize)> = Vec::new();
    let (mut lo, mut hi) = (0usize, n - 1);
    loop {
        let size = hi - lo + 1;
        if size <= 8 {
            short_sort(&mut elements[lo..=hi], &mut greater);
        } else {
            elements.swap(lo + size / 2, lo);
            let mut l = lo;
            let mut h = hi + 1;
            loop {
                loop {
                    l += 1;
                    if l > hi || greater(&elements[l], &elements[lo]) {
                        break;
                    }
                }
                loop {
                    h -= 1;
                    if h <= lo || greater(&elements[lo], &elements[h]) {
                        break;
                    }
                }
                if h < l {
                    break;
                }
                elements.swap(l, h);
            }
            elements.swap(lo, h);
            // `[lo, h-1]` and `[l, hi]` remain; anything between equals the
            // pivot. The larger range is pushed and the smaller iterated,
            // the binary's choice (the two are disjoint, so the result does
            // not depend on it).
            // `l` can run one past `hi`, so the sizes are signed.
            if (h - lo) as isize <= hi as isize - l as isize {
                if l < hi {
                    stack.push((l, hi));
                }
                if lo + 1 < h {
                    hi = h - 1;
                    continue;
                }
            } else {
                if lo + 1 < h {
                    stack.push((lo, h - 1));
                }
                if l < hi {
                    lo = l;
                    continue;
                }
            }
        }
        match stack.pop() {
            Some((next_lo, next_hi)) => {
                lo = next_lo;
                hi = next_hi;
            }
            None => return,
        }
    }
}

/// Both sorts' finish: move the maximum to the end, the first of several,
/// then the maximum of what is left.
fn short_sort<T>(elements: &mut [T], mut greater: impl FnMut(&T, &T) -> bool) {
    for hi in (1..elements.len()).rev() {
        let mut max = 0;
        for p in 1..=hi {
            if greater(&elements[p], &elements[max]) {
                max = p;
            }
        }
        elements.swap(max, hi);
    }
}

/// The C runtime's `qsort` (Microsoft's UCRT, which the MCC tools import),
/// for engine comparators that call elements equal or contradict
/// themselves: there the algorithm's own swaps decide the order, and any
/// other sort gives another one.
///
/// Runs of at most eight elements finish as [`qsort_elements`]' do. Longer
/// runs put their first, middle and last elements in order, partition around
/// the middle one where it stands, and leave out what equals it next to the
/// split.
pub fn crt_qsort<T>(elements: &mut [T], mut compare: impl FnMut(&T, &T) -> Ordering) {
    if elements.len() < 2 {
        return;
    }
    // Inclusive bounds, as the runtime keeps them.
    let mut stack: Vec<(usize, usize)> = Vec::new();
    let (mut lo, mut hi) = (0, elements.len() - 1);
    loop {
        let size = hi - lo + 1;
        if size <= 8 {
            short_sort(&mut elements[lo..=hi], |a, b| compare(a, b).is_gt());
        } else {
            let mut mid = lo + size / 2;
            for (a, b) in [(lo, mid), (lo, hi), (mid, hi)] {
                if compare(&elements[a], &elements[b]).is_gt() {
                    elements.swap(a, b);
                }
            }
            let (mut low, mut high) = (lo, hi);
            loop {
                if low < mid {
                    low += 1;
                    while low < mid && compare(&elements[low], &elements[mid]).is_le() {
                        low += 1;
                    }
                }
                if low >= mid {
                    low += 1;
                    while low <= hi && compare(&elements[low], &elements[mid]).is_le() {
                        low += 1;
                    }
                }
                high -= 1;
                while high > mid && compare(&elements[high], &elements[mid]).is_gt() {
                    high -= 1;
                }
                if high < low {
                    break;
                }
                elements.swap(low, high);
                // The pivot may just have moved.
                if mid == high {
                    mid = low;
                }
            }
            // Leave out what equals the pivot at the end of the low side.
            high += 1;
            if mid < high {
                high -= 1;
                while high > mid && compare(&elements[high], &elements[mid]).is_eq() {
                    high -= 1;
                }
            }
            if mid >= high {
                high -= 1;
                while high > lo && compare(&elements[high], &elements[mid]).is_eq() {
                    high -= 1;
                }
            }
            // The larger side waits. `low` can be one past `hi`.
            let sides = [(lo, high), (low, hi)];
            let (next, later) = if high + low >= hi + lo { (sides[1], sides[0]) } else { (sides[0], sides[1]) };
            if later.0 < later.1 {
                stack.push(later);
            }
            if next.0 < next.1 {
                (lo, hi) = next;
                continue;
            }
        }
        match stack.pop() {
            Some(range) => (lo, hi) = range,
            None => return,
        }
    }
}

/// [`qsort_elements`] on a key: the same order, ties included, as
/// `qsort_elements(elements, |a, b| greater(&key(a), &key(b)))`.
///
/// The sort runs over small `(key, index)` pairs and each element is moved
/// once at the end. Every comparison and swap the algorithm makes depends
/// only on the keys, so the pairs go through exactly the permutation the
/// elements would have; but a large element is no longer swapped at each
/// step, nor its key fetched through it on each comparison.
pub fn qsort_elements_by_key<T: Copy, K: Copy>(
    elements: &mut [T],
    key: impl Fn(&T) -> K,
    mut greater: impl FnMut(&K, &K) -> bool,
) {
    let mut keyed: Vec<(K, usize)> = elements.iter().enumerate().map(|(i, e)| (key(e), i)).collect();
    qsort_elements(&mut keyed, |a, b| greater(&a.0, &b.0));
    let sorted: Vec<T> = keyed.iter().map(|&(_, i)| elements[i]).collect();
    elements.copy_from_slice(&sorted);
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sorts_ascending() {
        let mut seed = 0x2545_F491_4F6C_DD1Du64;
        for n in [0usize, 1, 2, 7, 8, 9, 16, 33, 200] {
            let mut v: Vec<u32> = (0..n)
                .map(|_| {
                    seed ^= seed << 13;
                    seed ^= seed >> 7;
                    seed ^= seed << 17;
                    (seed % 17) as u32
                })
                .collect();
            let mut want = v.clone();
            want.sort_unstable();
            let mut runtime = v.clone();
            qsort_elements(&mut v, |a, b| a > b);
            assert_eq!(v, want, "n = {n}");
            crt_qsort(&mut runtime, |a, b| a.cmp(b));
            assert_eq!(runtime, want, "the runtime's, n = {n}");
        }
    }

    /// What the runtime's sort does with elements its comparator cannot
    /// order, on both sides of the short sort's limit: all equal, and each
    /// "before" the other whichever way they are asked.
    #[test]
    fn the_runtimes_sort_leaves_unordered_elements_where_its_swaps_do() {
        let sorted = |n: usize, answer: Ordering| {
            let mut v: Vec<usize> = (0..n).collect();
            crt_qsort(&mut v, |_, _| answer);
            v
        };
        for answer in [Ordering::Equal, Ordering::Less] {
            assert_eq!(sorted(2, answer), [1, 0]);
            assert_eq!(sorted(3, answer), [1, 2, 0]);
            assert_eq!(sorted(8, answer), [1, 2, 3, 4, 5, 6, 7, 0]);
        }
        // Nine equal elements all belong to the pivot, so nothing moves.
        assert_eq!(sorted(9, Ordering::Equal), [0, 1, 2, 3, 4, 5, 6, 7, 8]);
        // Nine that are each before the pivot leave the last one out, and
        // the other eight take the short sort.
        assert_eq!(sorted(9, Ordering::Less), [1, 2, 3, 4, 5, 6, 7, 0, 8]);
    }

    /// The keyed sort puts every element, ties included, where the plain
    /// sort on the same comparison does, at every size either side of the
    /// short-sort cut-off.
    #[test]
    fn the_keyed_sort_leaves_ties_where_the_plain_sort_does() {
        let mut seed = 0x9E37_79B9_7F4A_7C15u64;
        for n in [0usize, 1, 2, 8, 9, 31, 500] {
            let v: Vec<(u32, usize)> = (0..n)
                .map(|i| {
                    seed ^= seed << 13;
                    seed ^= seed >> 7;
                    seed ^= seed << 17;
                    ((seed % 5) as u32, i)
                })
                .collect();
            let mut plain = v.clone();
            qsort_elements(&mut plain, |a, b| a.0 > b.0);
            let mut keyed = v;
            qsort_elements_by_key(&mut keyed, |e| e.0, |a, b| a > b);
            assert_eq!(keyed, plain, "n = {n}");
        }
    }

    /// Ties come out in the order this algorithm leaves them, which is
    /// the whole reason it is ported: a stable sort keeps `[a, b, c]` for
    /// three equal keys, and this does not.
    #[test]
    fn equal_keys_come_out_in_the_algorithms_order() {
        // Short sort: the first maximum moves to the end, so of equal
        // keys the first goes last.
        let mut v = [(0, 'a'), (0, 'b'), (0, 'c')];
        qsort_elements(&mut v, |x, y| x.0 > y.0);
        assert_eq!(v.map(|e| e.1), ['b', 'c', 'a']);

        // Partition path: nine equal keys. The middle one is swapped to
        // the front; equal keys stop neither scan, so nothing else moves
        // and the whole run is final.
        let mut v: Vec<(u8, usize)> = (0..9).map(|i| (0, i)).collect();
        qsort_elements(&mut v, |x, y| x.0 > y.0);
        let order: Vec<usize> = v.iter().map(|e| e.1).collect();
        assert_eq!(order, [4, 1, 2, 3, 0, 5, 6, 7, 8]);
    }
}
