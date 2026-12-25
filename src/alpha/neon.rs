//! NEON forms of the premultiplied passes. They do the same integer arithmetic
//! as the portable passes, and the same `f32` operations one at a time, so they
//! give the same bytes.

use std::arch::aarch64::*;

use super::{
    AlphaPasses, DOWN_BIAS, FINE_BITS, FULL, FixedTaps, WEIGHT_BITS, down_from, premultiply_scalar,
    unpremultiply_scalar,
};

// SAFETY (every wrapper below): NEON is part of every aarch64 target,
// and each function checks its slice bounds itself.
pub(super) const PASSES: AlphaPasses = AlphaPasses {
    premultiply: |rgba, out| unsafe { premultiply(rgba, out) },
    across: |taps, whole, lanes, out| unsafe { across(taps, whole, lanes, out) },
    down: |ring, rows, weights, whole, out| unsafe { down(ring, rows, weights, whole, out) },
    accumulate: crate::down::neon::ACCUMULATE,
    unpremultiply: |sums, out| unsafe { unpremultiply(sums, out) },
};

/// Eight pixels per step, split into channels by `vld4`.
///
/// # Safety
///
/// None beyond NEON: the lengths are checked here.
unsafe fn premultiply(rgba: &[u8], out: &mut [i16]) {
    let pixels = rgba.len() / 4;
    assert!(out.len() >= pixels * 4);
    let mut x = 0;
    // SAFETY: each load and store covers eight whole pixels inside the
    // slices.
    unsafe {
        let flip = vdupq_n_u16(0x8000);
        let full = vdup_n_u8(255);
        while x + 8 <= pixels {
            let p = vld4_u8(rgba.as_ptr().add(x * 4));
            // `c * a` fits a `u16`; flipping the top bit takes 32768.
            let lane = |v: uint16x8_t| vreinterpretq_s16_u16(veorq_u16(v, flip));
            vst4q_s16(
                out.as_mut_ptr().add(x * 4),
                int16x8x4_t(
                    lane(vmull_u8(p.0, p.3)),
                    lane(vmull_u8(p.1, p.3)),
                    lane(vmull_u8(p.2, p.3)),
                    lane(vmull_u8(p.3, full)),
                ),
            );
            x += 8;
        }
    }
    premultiply_scalar(&rgba[x * 4..pixels * 4], &mut out[x * 4..]);
}

/// The four lanes of the value at a whole (negated) weight.
///
/// # Safety
///
/// None beyond NEON.
#[inline(always)]
unsafe fn whole(lanes: int16x4_t) -> int32x4_t {
    // SAFETY: NEON is part of every aarch64 target, and only registers are
    // read.
    unsafe { vnegq_s32(vshll_n_s16::<{ WEIGHT_BITS }>(lanes)) }
}

/// One output per step, its taps four at a time on four chains of sums, each
/// tap's weight a lane of one register.
///
/// # Safety
///
/// None beyond NEON: every window is checked to lie inside `lanes`, and
/// `out` to hold every output's halves.
unsafe fn across(taps: &FixedTaps, whole_taps: &[u16], lanes: &[i16], out: &mut [i16]) {
    let len = taps.len;
    let half = out.len() / 2;
    assert!(half >= taps.outputs() * 4);
    let coarse = out.as_mut_ptr();
    for (i, (place, start, weights)) in taps.placed_windows().enumerate() {
        let window = &lanes[start * 4..][..len * 4];
        let (p, w) = (window.as_ptr(), weights.as_ptr());
        // SAFETY: `window` holds four lanes for each of `len` taps, and
        // `weights` a weight; a step loads those of four taps or one that are
        // below `len`. Each store covers four samples of output `i`, which is
        // below `taps.outputs()`, in either half of `out`.
        unsafe {
            let none = vdupq_n_s32(0);
            let mut s = [none; 4];
            if let Some(&k) = whole_taps.get(place) {
                let tap = &window[usize::from(k) * 4..][..4];
                s[0] = whole(vld1_s16(tap.as_ptr()));
            }
            let mut t = 0;
            while t + 4 <= len {
                let k = vld1_s16(w.add(t));
                let (a, b) = (vld1q_s16(p.add(t * 4)), vld1q_s16(p.add(t * 4 + 8)));
                s[0] = vmlal_lane_s16::<0>(s[0], vget_low_s16(a), k);
                s[1] = vmlal_high_lane_s16::<1>(s[1], a, k);
                s[2] = vmlal_lane_s16::<2>(s[2], vget_low_s16(b), k);
                s[3] = vmlal_high_lane_s16::<3>(s[3], b, k);
                t += 4;
            }
            while t < len {
                s[0] = vmlal_n_s16(s[0], vld1_s16(p.add(t * 4)), *w.add(t));
                t += 1;
            }
            let sums = vaddq_s32(vaddq_s32(s[0], s[1]), vaddq_s32(s[2], s[3]));
            // The ring halves as `split_ring` makes them.
            let round = vdupq_n_s32(1 << (WEIGHT_BITS - FINE_BITS));
            let steps = vshrq_n_s32::<{ WEIGHT_BITS + 1 - FINE_BITS }>(vsubq_s32(round, sums));
            let low = vandq_s32(steps, vdupq_n_s32((1 << FINE_BITS) - 1));
            let coarse = coarse.add(i * 4);
            vst1_s16(coarse, vqmovn_s32(vshrq_n_s32::<{ FINE_BITS }>(steps)));
            vst1_s16(coarse.add(half), vmovn_s32(low));
        }
    }
}

/// Sixteen columns per step, then eight, the coarse and fine halves side by
/// side.
///
/// # Safety
///
/// None beyond NEON: every row is checked to hold both halves inside
/// `ring`.
unsafe fn down(
    ring: &[i16],
    rows: &[usize],
    weights: &[i16],
    whole_row: Option<usize>,
    out: &mut [i32],
) {
    let len = out.len();
    assert!(weights.len() >= rows.len());
    assert!(
        rows.iter()
            .chain(&whole_row)
            .all(|&r| r + 2 * len <= ring.len())
    );
    let mut x = 0;
    // SAFETY: the rows were checked above, and each step's columns are below
    // `len`.
    unsafe {
        while x + 16 <= len {
            down_eights::<2>(ring, rows, weights, whole_row, out, x);
            x += 16;
        }
        if x + 8 <= len {
            down_eights::<1>(ring, rows, weights, whole_row, out, x);
            x += 8;
        }
    }
    down_from(ring, rows, weights, whole_row, out, x);
}

/// `N` times eight columns from `x` on.
///
/// # Safety
///
/// Every row holds twice `out.len()` samples inside `ring`, there is a weight
/// for each, and the columns are below `out.len()`.
#[inline(always)]
unsafe fn down_eights<const N: usize>(
    ring: &[i16],
    rows: &[usize],
    weights: &[i16],
    whole_row: Option<usize>,
    out: &mut [i32],
    x: usize,
) {
    let len = out.len();
    let (base, o) = (ring.as_ptr(), out.as_mut_ptr());
    // SAFETY: every read is below `2 * len` past a row's start and every write
    // below `len` in `out`, as the caller says.
    unsafe {
        let load = |r: usize, n: usize| {
            let p = base.add(r + x + n * 8);
            (vld1q_s16(p), vld1q_s16(p.add(len)))
        };
        let mut s = [[vdupq_n_s32(0); 4]; N];
        if let Some(r) = whole_row {
            for (n, s) in s.iter_mut().enumerate() {
                let (c, f) = load(r, n);
                *s = [
                    whole(vget_low_s16(c)),
                    vnegq_s32(vshll_high_n_s16::<{ WEIGHT_BITS }>(c)),
                    whole(vget_low_s16(f)),
                    vnegq_s32(vshll_high_n_s16::<{ WEIGHT_BITS }>(f)),
                ];
            }
        }
        for (&r, &w) in rows.iter().zip(weights) {
            let w = vdupq_n_s16(w);
            for (n, s) in s.iter_mut().enumerate() {
                let (c, f) = load(r, n);
                s[0] = vmlal_s16(s[0], vget_low_s16(c), vget_low_s16(w));
                s[1] = vmlal_high_s16(s[1], c, w);
                s[2] = vmlal_s16(s[2], vget_low_s16(f), vget_low_s16(w));
                s[3] = vmlal_high_s16(s[3], f, w);
            }
        }
        let half = vdupq_n_s32(1 << (FINE_BITS - 1));
        let join = |c, f| vaddq_s32(c, vshrq_n_s32::<{ FINE_BITS }>(vaddq_s32(f, half)));
        for (n, s) in s.iter().enumerate() {
            let o = o.add(x + n * 8);
            vst1q_s32(o, join(s[0], s[2]));
            vst1q_s32(o.add(4), join(s[1], s[3]));
        }
    }
}

/// Eight pixels per step, split into channels by `vld4`; `f32`
/// operations one at a time, as the portable pass does them.
///
/// # Safety
///
/// None beyond NEON: the lengths are checked here.
unsafe fn unpremultiply(sums: &[i32], out: &mut [u8]) {
    let pixels = sums.len() / 4;
    assert!(out.len() >= pixels * 4);
    let mut x = 0;
    // SAFETY: each load and store covers eight whole pixels inside the
    // slices.
    unsafe {
        let (bias, zero, full) = (vdupq_n_s32(DOWN_BIAS), vdupq_n_s32(0), vdupq_n_s32(FULL));
        let (scale, half) = (vdupq_n_f32(255.0), vdupq_n_f32(0.5));
        let to_byte = vdupq_n_f32(1.0 / 4_177_920.0);
        // Four pixels' bytes, channel by channel.
        let four = |s: int32x4x4_t| {
            let alpha = vminq_s32(vmaxq_s32(vsubq_s32(bias, s.3), zero), full);
            let a = vcvtq_f32_s32(alpha);
            // Pixels with no alpha come out as zeros.
            let keep = vmvnq_u32(vceqzq_s32(alpha));
            let level = |c: int32x4_t| {
                let colour = vminq_s32(vmaxq_s32(vsubq_s32(bias, c), zero), alpha);
                let v = vaddq_f32(vdivq_f32(vmulq_f32(vcvtq_f32_s32(colour), scale), a), half);
                vandq_u32(vcvtq_u32_f32(vminq_f32(v, scale)), keep)
            };
            let alpha_byte = vcvtq_u32_f32(vaddq_f32(vmulq_f32(a, to_byte), half));
            [
                level(s.0),
                level(s.1),
                level(s.2),
                vandq_u32(alpha_byte, keep),
            ]
        };
        while x + 8 <= pixels {
            let p = sums.as_ptr().add(x * 4);
            let (lo, hi) = (four(vld4q_s32(p)), four(vld4q_s32(p.add(16))));
            let byte = |c: usize| vmovn_u16(vcombine_u16(vmovn_u32(lo[c]), vmovn_u32(hi[c])));
            vst4_u8(
                out.as_mut_ptr().add(x * 4),
                uint8x8x4_t(byte(0), byte(1), byte(2), byte(3)),
            );
            x += 8;
        }
    }
    unpremultiply_scalar(&sums[x * 4..pixels * 4], &mut out[x * 4..pixels * 4]);
}
