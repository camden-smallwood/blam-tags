//! Bungie's `qsort_elements` (`cseries/sort.cpp`), ported so that a port
//! of tool code which sorts with it lands ties where tool does.
//!
//! It is an unstable quicksort, so elements that compare equal come out
//! in an order that depends on the algorithm and the input order. When
//! tool code goes on to read that order (the point welder takes the first
//! element of a run of equals as its survivor, see [`crate::weld`]), any
//! other sort, `sort_unstable_by` included, gives a different answer.
//! Halo 3 MCC `tool.exe` has it at `sub_140829850`.

/// Sort `elements` ascending, where `greater(a, b)` says `a` sorts after
/// `b`. The comparator has the shape tool's comparators have: a boolean
/// "greater than", not an [`std::cmp::Ordering`].
///
/// Runs of at most eight elements are finished by moving the maximum to
/// the end (the first maximum wins); longer runs partition around their
/// middle element, swapped to the front first.
pub(crate) fn qsort_elements<T>(elements: &mut [T], mut greater: impl FnMut(&T, &T) -> bool) {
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
            // The short sort: repeatedly move the maximum to the end.
            while hi > lo {
                let mut max = lo;
                for p in lo + 1..=hi {
                    if greater(&elements[p], &elements[max]) {
                        max = p;
                    }
                }
                elements.swap(max, hi);
                hi -= 1;
            }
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

/// [`qsort_elements`] on a key: the same order, ties included, as
/// `qsort_elements(elements, |a, b| greater(&key(a), &key(b)))`.
///
/// The sort runs over small `(key, index)` pairs and each element is moved
/// once at the end. Every comparison and swap the algorithm makes depends
/// only on the keys, so the pairs go through exactly the permutation the
/// elements would have; but a large element is no longer swapped at each
/// step, nor its key fetched through it on each comparison.
pub(crate) fn qsort_elements_by_key<T: Copy, K: Copy>(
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
            qsort_elements(&mut v, |a, b| a > b);
            assert_eq!(v, want, "n = {n}");
        }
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
            let mut keyed = v.clone();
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
