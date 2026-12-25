//! NEON forms of the opaque passes. They do the same integer arithmetic as the
//! portable passes and round the same way, so they give the same bytes.

use std::arch::aarch64::*;

use super::{Across, FixedTaps, Passes};

// SAFETY (every wrapper below): NEON is part of every aarch64 target,
// and each function checks its slice bounds itself.
pub(super) const PASSES: Passes = Passes {
    across: Across::Colour {
        four: |taps, source, out| unsafe { across_colour::<4>(taps, source, out) },
        three: |taps, source, out| unsafe { across_colour::<3>(taps, source, out) },
    },
    down: |ring, rows, weights, out| unsafe { down(ring, rows, weights, out) },
    accumulate: crate::down::neon::ACCUMULATE,
    plane: |taps, source, out| unsafe { across_plane(taps, source, out) },
    widen: |rgb, rgba| unsafe { rgb_to_rgba(rgb, rgba) },
};

/// The three colour sums of pixel `i` into `out`, which holds `count`
/// pixels of three samples: one four-sample store when another pixel
/// follows to overwrite the fourth, else through a copy.
///
/// # Safety
///
/// `i < count` and `out` holds `count * 3` samples.
#[inline(always)]
unsafe fn store_three(out: *mut i16, count: usize, i: usize, sums: int16x4_t) {
    // SAFETY: a four-sample store at `i * 3` ends inside `out` unless
    // `i` is the last pixel.
    unsafe {
        if i + 1 < count {
            vst1_s16(out.add(i * 3), sums);
        } else {
            let mut last = [0i16; 4];
            vst1_s16(last.as_mut_ptr(), sums);
            std::ptr::copy_nonoverlapping(last.as_ptr(), out.add(i * 3), 3);
        }
    }
}

/// Across from `B`-byte pixels, RGBA (4) or RGB (3), keeping the three
/// colour sums of each output pixel. Each step takes four taps' pixels
/// as two vectors of two pixels at four 16-bit lanes: an RGBA load
/// widened as it is, an RGB load spread by one table lookup a vector,
/// its fourth lane zero. Either way the multiplies are the same, and an
/// RGB row is never spread to four bytes first.
///
/// # Safety
///
/// Every tap must lie inside `source`, and `out` must hold
/// `taps.outputs()` pixels of three samples.
pub(super) unsafe fn across_colour<const B: usize>(
    taps: &FixedTaps,
    source: &[u8],
    out: &mut [i16],
) {
    let count = taps.outputs();
    assert!(out.len() >= count * 3);
    let len = taps.len;
    let base = out.as_mut_ptr();
    // SAFETY: `i < count` and `out` holds `count * 3` samples.
    let store = |i: usize, sums: int16x4_t| unsafe { store_three(base, count, i, sums) };
    if len.is_multiple_of(4) {
        // Bytes of RGB pixels 0 and 1, then 2 and 3, of a 16-byte load,
        // each to four 16-bit lanes; index 255 gives zero.
        const LOW: [u8; 16] = [
            0, 255, 1, 255, 2, 255, 255, 255, 3, 255, 4, 255, 5, 255, 255, 255,
        ];
        const HIGH: [u8; 16] = [
            6, 255, 7, 255, 8, 255, 255, 255, 9, 255, 10, 255, 11, 255, 255, 255,
        ];
        // SAFETY: each table is 16 bytes.
        let (low, high) = unsafe { (vld1q_u8(LOW.as_ptr()), vld1q_u8(HIGH.as_ptr())) };
        let end = source.len();
        for (i, (start, weights)) in taps.windows().enumerate() {
            let pixels = &source[start * B..][..len * B];
            let (p, w) = (pixels.as_ptr(), weights.as_ptr());
            // SAFETY: `pixels` holds `len` pixels and `weights` `len`
            // weights, `len` a multiple of four. An RGBA step loads its
            // four pixels' 16 bytes. An RGB step loads 16 bytes for its
            // 12: straight from `source` for every step of a window
            // whose last step's 16 bytes lie inside it, decided once per
            // window, else from a copy of the 12 for each step. Every
            // 4-weight load is inside `weights`.
            let sums = unsafe {
                let step = |s: [int32x4_t; 4], four: uint8x16_t, t: usize| {
                    let (lo, hi) = if B == 4 {
                        (
                            vreinterpretq_s16_u16(vmovl_u8(vget_low_u8(four))),
                            vreinterpretq_s16_u16(vmovl_high_u8(four)),
                        )
                    } else {
                        (
                            vreinterpretq_s16_u8(vqtbl1q_u8(four, low)),
                            vreinterpretq_s16_u8(vqtbl1q_u8(four, high)),
                        )
                    };
                    let k = vld1_s16(w.add(t));
                    [
                        vmlal_lane_s16::<0>(s[0], vget_low_s16(lo), k),
                        vmlal_high_lane_s16::<1>(s[1], lo, k),
                        vmlal_lane_s16::<2>(s[2], vget_low_s16(hi), k),
                        vmlal_high_lane_s16::<3>(s[3], hi, k),
                    ]
                };
                let mut s = [
                    vdupq_n_s32(-(super::RING_BIAS << 7)),
                    vdupq_n_s32(0),
                    vdupq_n_s32(0),
                    vdupq_n_s32(0),
                ];
                let mut t = 0;
                if B == 4 {
                    while t < len {
                        s = step(s, vld1q_u8(p.add(t * 4)), t);
                        t += 4;
                    }
                } else if start * 3 + len * 3 + 4 <= end {
                    while t < len {
                        let four = vld1q_u8(p.add(t * 3));
                        s = step(s, four, t);
                        t += 4;
                    }
                } else {
                    while t < len {
                        let at = t * 3;
                        let four = if start * 3 + at + 16 <= end {
                            vld1q_u8(p.add(at))
                        } else {
                            let mut copy = [0u8; 16];
                            copy[..12].copy_from_slice(&pixels[at..at + 12]);
                            vld1q_u8(copy.as_ptr())
                        };
                        s = step(s, four, t);
                        t += 4;
                    }
                }
                let sum = vaddq_s32(vaddq_s32(s[0], s[1]), vaddq_s32(s[2], s[3]));
                vqrshrn_n_s32::<7>(sum)
            };
            store(i, sums);
        }
        return;
    }
    if B == 3 {
        // Windows are padded to whole steps unless the source is
        // narrower than one: a few pixels a row.
        super::across_scalar::<3>(taps, source, out);
        return;
    }
    for (i, (start, weights)) in taps.windows().enumerate() {
        let pixels = &source[start * 4..][..len * 4];
        let p = pixels.as_ptr();
        // SAFETY: every load is inside `pixels`.
        let sums = unsafe {
            let (mut a, mut b) = (vdupq_n_s32(-(super::RING_BIAS << 7)), vdupq_n_s32(0));
            let mut t = 0;
            while t + 2 <= len {
                let two = vreinterpretq_s16_u16(vmovl_u8(vld1_u8(p.add(t * 4))));
                a = vmlal_n_s16(a, vget_low_s16(two), weights[t]);
                b = vmlal_n_s16(b, vget_high_s16(two), weights[t + 1]);
                t += 2;
            }
            if t < len {
                let mut last = [0u8; 8];
                last[..4].copy_from_slice(&pixels[t * 4..t * 4 + 4]);
                let one = vreinterpretq_s16_u16(vmovl_u8(vld1_u8(last.as_ptr())));
                a = vmlal_n_s16(a, vget_low_s16(one), weights[t]);
            }
            vqrshrn_n_s32::<7>(vaddq_s32(a, b))
        };
        store(i, sums);
    }
}

/// Across a row of single samples, eight taps per step and the four that can be
/// left, against as many weights at once.
///
/// # Safety
///
/// None beyond NEON: every window is checked to lie inside `source`.
unsafe fn across_plane(taps: &FixedTaps, source: &[u8], out: &mut [i16]) {
    let len = taps.len;
    if !len.is_multiple_of(4) {
        // Only when the source is narrower than one step.
        super::across_scalar::<1>(taps, source, out);
        return;
    }
    assert!(out.len() >= taps.outputs());
    let o = out.as_mut_ptr();
    for (i, (start, weights)) in taps.windows().enumerate() {
        let samples = &source[start..][..len];
        let (p, w) = (samples.as_ptr(), weights.as_ptr());
        // SAFETY: `samples` and `weights` hold `len` each, a multiple of four.
        // Each eight-tap step loads eight of both, and the last one four of
        // both, the samples by a read of four bytes that needs no alignment.
        // Output `i` is below `taps.outputs()`, which `out` holds.
        unsafe {
            let (mut a, mut b) = (vdupq_n_s32(0), vdupq_n_s32(0));
            let mut t = 0;
            while t + 8 <= len {
                let v = vreinterpretq_s16_u16(vmovl_u8(vld1_u8(p.add(t))));
                let k = vld1q_s16(w.add(t));
                a = vmlal_s16(a, vget_low_s16(v), vget_low_s16(k));
                b = vmlal_high_s16(b, v, k);
                t += 8;
            }
            if t < len {
                let four = p.add(t).cast::<u32>().read_unaligned();
                let v = vreinterpretq_s16_u16(vmovl_u8(vcreate_u8(u64::from(four))));
                a = vmlal_s16(a, vget_low_s16(v), vld1_s16(w.add(t)));
            }
            // The four parts of the sum together, in every lane.
            let sum = vaddq_s32(a, b);
            let sum = vpaddq_s32(sum, sum);
            let sum = vpaddq_s32(sum, sum);
            let sum = vsubq_s32(sum, vdupq_n_s32(super::RING_BIAS << 7));
            vst1_lane_s16::<0>(o.add(i), vqrshrn_n_s32::<7>(sum));
        }
    }
}

/// # Safety
///
/// None beyond NEON: every row is checked to hold `out.len()` samples
/// inside `ring`.
pub(super) unsafe fn down(ring: &[i16], rows: &[usize], weights: &[i16], out: &mut [u8]) {
    let len = out.len();
    assert!(rows.iter().all(|&r| r + len <= ring.len()));
    let (base, o) = (ring.as_ptr(), out.as_mut_ptr());
    let mut x = 0;
    // SAFETY: every read is below `len` past a row's start, inside
    // `ring` by the check above; every write is below `len` in `out`.
    unsafe {
        while x + 16 <= len {
            let mut s = [vdupq_n_s32(super::RING_BIAS << 14); 4];
            for (&r, &w) in rows.iter().zip(weights) {
                let p = base.add(r + x);
                let (v0, v1) = (vld1q_s16(p), vld1q_s16(p.add(8)));
                s[0] = vmlal_n_s16(s[0], vget_low_s16(v0), w);
                s[1] = vmlal_high_n_s16(s[1], v0, w);
                s[2] = vmlal_n_s16(s[2], vget_low_s16(v1), w);
                s[3] = vmlal_high_n_s16(s[3], v1, w);
            }
            let n = s.map(|s| vqmovun_s32(vrshrq_n_s32::<21>(s)));
            let lo = vqmovn_u16(vcombine_u16(n[0], n[1]));
            let hi = vqmovn_u16(vcombine_u16(n[2], n[3]));
            vst1q_u8(o.add(x), vcombine_u8(lo, hi));
            x += 16;
        }
        while x + 4 <= len {
            let mut s = vdupq_n_s32(super::RING_BIAS << 14);
            for (&r, &w) in rows.iter().zip(weights) {
                s = vmlal_n_s16(s, vld1_s16(base.add(r + x)), w);
            }
            let n = vqmovun_s32(vrshrq_n_s32::<21>(s));
            let b = vqmovn_u16(vcombine_u16(n, n));
            let bytes: [u8; 8] = std::mem::transmute(b);
            std::ptr::copy_nonoverlapping(bytes.as_ptr(), o.add(x), 4);
            x += 4;
        }
    }
    for (x, out) in out.iter_mut().enumerate().skip(x) {
        *out = super::down_one(ring, rows, weights, x);
    }
}

/// # Safety
///
/// `rgba` holds at least four bytes for every three of `rgb`.
pub(super) unsafe fn rgb_to_rgba(rgb: &[u8], rgba: &mut [u8]) {
    let pixels = rgb.len() / 3;
    assert!(rgba.len() >= pixels * 4);
    let mut i = 0;
    // SAFETY: each step reads 48 bytes and writes 64 inside the slices.
    unsafe {
        let alpha = vdupq_n_u8(255);
        while i + 16 <= pixels {
            let v = vld3q_u8(rgb.as_ptr().add(i * 3));
            vst4q_u8(
                rgba.as_mut_ptr().add(i * 4),
                uint8x16x4_t(v.0, v.1, v.2, alpha),
            );
            i += 16;
        }
    }
    super::rgb_to_rgba_scalar(&rgb[i * 3..], &mut rgba[i * 4..]);
}
