//! The x86-64 forms of adding filtered rows to sums: SSE2 and AVX2. `pmaddwd`
//! multiplies pairs of 16-bit values and adds each pair, so two rows are
//! interleaved column by column against their two weights, as the down passes
//! do. A row without a partner is interleaved with zeros.

use std::arch::x86_64::*;

use super::{Accumulate, accumulate_from};
use crate::taps::weight_pair as pair;

// SAFETY: SSE2 is part of every x86-64 target, and the function checks its
// slice bounds itself.
pub(crate) const SSE2: Accumulate = |rows, weights, sums| unsafe { sse2(rows, weights, sums) };

// SAFETY: only the passes of kernels that need AVX2 hold this one, which are
// handed out after detecting it, and the function checks its slice bounds
// itself.
pub(crate) const AVX2: Accumulate = |rows, weights, sums| unsafe { avx2(rows, weights, sums) };

/// Checks that `rows` holds a row as long as the sums for each weight.
fn check(rows: &[i16], weights: &[i16], sums: &[i32]) {
    assert!(rows.len() == weights.len() * sums.len());
}

/// Eight columns per step.
///
/// # Safety
///
/// SSE2, which every x86-64 host has.
#[target_feature(enable = "sse2")]
unsafe fn sse2(rows: &[i16], weights: &[i16], sums: &mut [i32]) {
    check(rows, weights, sums);
    // SAFETY: checked above.
    let x = unsafe { sse2_from(rows, weights, sums, 0) };
    accumulate_from(rows, weights, sums, x);
}

/// Columns `x..` eight at a time; returns the first column left.
///
/// # Safety
///
/// The slices were checked as [`check`] does.
#[inline(always)]
unsafe fn sse2_from(rows: &[i16], weights: &[i16], sums: &mut [i32], mut x: usize) -> usize {
    let (len, n) = (sums.len(), weights.len());
    let (p, s) = (rows.as_ptr(), sums.as_mut_ptr());
    // SAFETY: every read is below `len` past the start of one of the `n` rows,
    // and every sum read or written is below `len`, by the caller's check.
    unsafe {
        while x + 8 <= len {
            let (lo_at, hi_at) = (s.add(x).cast::<__m128i>(), s.add(x + 4).cast::<__m128i>());
            let (mut lo, mut hi) = (_mm_loadu_si128(lo_at), _mm_loadu_si128(hi_at));
            let mut k = 0;
            while k < n {
                let a = _mm_loadu_si128(p.add(k * len + x).cast());
                let (b, w) = if k + 1 < n {
                    let b = _mm_loadu_si128(p.add((k + 1) * len + x).cast());
                    (b, pair(weights[k], weights[k + 1]))
                } else {
                    (_mm_setzero_si128(), pair(weights[k], 0))
                };
                let w = _mm_set1_epi32(w);
                lo = _mm_add_epi32(lo, _mm_madd_epi16(_mm_unpacklo_epi16(a, b), w));
                hi = _mm_add_epi32(hi, _mm_madd_epi16(_mm_unpackhi_epi16(a, b), w));
                k += 2;
            }
            _mm_storeu_si128(lo_at, lo);
            _mm_storeu_si128(hi_at, hi);
            x += 8;
        }
    }
    x
}

/// Sixteen columns per step, then eight as the 128-bit body does. The products
/// come out by 128-bit lane, and are put in order before they are added.
///
/// # Safety
///
/// The host has AVX2.
#[target_feature(enable = "avx2")]
unsafe fn avx2(rows: &[i16], weights: &[i16], sums: &mut [i32]) {
    check(rows, weights, sums);
    let (len, n) = (sums.len(), weights.len());
    let (p, s) = (rows.as_ptr(), sums.as_mut_ptr());
    let mut x = 0;
    // SAFETY: every read is below `len` past the start of one of the `n` rows,
    // and every sum read or written is below `len`, by the check above; the
    // caller has AVX2.
    unsafe {
        while x + 16 <= len {
            // Columns 0-3 and 8-11, then 4-7 and 12-15.
            let (mut lo, mut hi) = (_mm256_setzero_si256(), _mm256_setzero_si256());
            let mut k = 0;
            while k < n {
                let a = _mm256_loadu_si256(p.add(k * len + x).cast());
                let (b, w) = if k + 1 < n {
                    let b = _mm256_loadu_si256(p.add((k + 1) * len + x).cast());
                    (b, pair(weights[k], weights[k + 1]))
                } else {
                    (_mm256_setzero_si256(), pair(weights[k], 0))
                };
                let w = _mm256_set1_epi32(w);
                lo = _mm256_add_epi32(lo, _mm256_madd_epi16(_mm256_unpacklo_epi16(a, b), w));
                hi = _mm256_add_epi32(hi, _mm256_madd_epi16(_mm256_unpackhi_epi16(a, b), w));
                k += 2;
            }
            let (first, second) = (
                _mm256_permute2x128_si256::<0x20>(lo, hi),
                _mm256_permute2x128_si256::<0x31>(lo, hi),
            );
            let (a, b) = (s.add(x).cast::<__m256i>(), s.add(x + 8).cast::<__m256i>());
            _mm256_storeu_si256(a, _mm256_add_epi32(_mm256_loadu_si256(a), first));
            _mm256_storeu_si256(b, _mm256_add_epi32(_mm256_loadu_si256(b), second));
            x += 16;
        }
        x = sse2_from(rows, weights, sums, x);
    }
    accumulate_from(rows, weights, sums, x);
}
