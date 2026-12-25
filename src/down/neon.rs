//! The NEON form of adding filtered rows to sums.

use std::arch::aarch64::*;

use super::{Accumulate, accumulate_from, accumulate_scalar};

// SAFETY: NEON is part of every aarch64 target, and the function checks its
// slice bounds itself.
pub(crate) const ACCUMULATE: Accumulate = |rows, weights, sums| unsafe {
    match weights.len() {
        4 => accumulate::<4>(rows, weights, sums),
        3 => accumulate::<3>(rows, weights, sums),
        2 => accumulate::<2>(rows, weights, sums),
        1 => accumulate::<1>(rows, weights, sums),
        _ => accumulate_scalar(rows, weights, sums),
    }
};

/// `N` rows at once, sixteen columns per step, then eight.
///
/// # Safety
///
/// None beyond NEON: the lengths are checked here.
unsafe fn accumulate<const N: usize>(rows: &[i16], weights: &[i16], sums: &mut [i32]) {
    let len = sums.len();
    assert!(weights.len() == N && rows.len() == N * len);
    let (p, w) = (rows.as_ptr(), weights.as_ptr());
    let s = sums.as_mut_ptr();
    let mut x = 0;
    // SAFETY: every read is below `len` past the start of one of the `N` rows
    // of `len` samples, every weight is one of the `N`, and every sum read or
    // written is below `len`, by the check above.
    unsafe {
        let eight = |x: usize| {
            let mut lo = vld1q_s32(s.add(x));
            let mut hi = vld1q_s32(s.add(x + 4));
            for k in 0..N {
                let v = vld1q_s16(p.add(k * len + x));
                lo = vmlal_n_s16(lo, vget_low_s16(v), *w.add(k));
                hi = vmlal_high_n_s16(hi, v, *w.add(k));
            }
            vst1q_s32(s.add(x), lo);
            vst1q_s32(s.add(x + 4), hi);
        };
        while x + 16 <= len {
            eight(x);
            eight(x + 8);
            x += 16;
        }
        if x + 8 <= len {
            eight(x);
            x += 8;
        }
    }
    accumulate_from(rows, weights, sums, x);
}
