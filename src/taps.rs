//! Lanczos3 taps: which source samples make each output sample of one axis,
//! and their weights in fixed point.

/// The most source samples to one output sample along an axis. The weights are
/// fractions of 1/16384, and a window this wide has over 24,000 of them; past
/// it, rounding would leave too little of each weight to keep the picture's
/// levels.
pub(crate) const MAX_REDUCTION: u32 = 4096;

/// The tap length of Lanczos3 from `from` to `to` samples.
pub(crate) fn tap_len(from: u32, to: u32) -> usize {
    let support = 3.0 * (f64::from(from) / f64::from(to)).max(1.0);
    ((2.0 * support).ceil() as usize + 2).min(from as usize)
}

/// Output `i`'s Lanczos3 weights in `f64`, normalised to sum to one,
/// written over `slot` (the tap length long); returns its first source
/// sample.
fn taps_f64_one(from: u32, to: u32, i: usize, slot: &mut [f64]) -> usize {
    fn sinc(x: f64) -> f64 {
        if x == 0.0 {
            1.0
        } else {
            let a = x * std::f64::consts::PI;
            a.sin() / a
        }
    }
    let weight = |x: f64| {
        let x = x.abs();
        if x < 3.0 {
            sinc(x) * sinc(x / 3.0)
        } else {
            0.0
        }
    };
    let ratio = f64::from(from) / f64::from(to);
    let scale = ratio.max(1.0);
    let support = 3.0 * scale;
    let len = slot.len();
    let centre = (i as f64 + 0.5) * ratio;
    let left = ((centre - support).floor().max(0.0) as usize).min(from as usize - 1);
    let right = ((centre + support).ceil() as usize).clamp(left + 1, from as usize);
    let start = left.min(from as usize - len);
    slot.fill(0.0);
    let mut sum = 0.0;
    for x in left..right {
        let w = weight((x as f64 + 0.5 - centre) / scale);
        slot[x - start] = w;
        sum += w;
    }
    if sum != 0.0 {
        for w in &mut slot[left - start..right - start] {
            *w /= sum;
        }
    }
    start
}

/// Fractional bits of an opaque weight: one is `1 << WEIGHT_BITS`.
pub(crate) const WEIGHT_BITS: i32 = 14;

/// Every output sample's taps along one axis, `len` long, in fixed point.
pub(crate) struct FixedTaps {
    pub(crate) len: usize,
    pub(crate) starts: Vec<usize>,
    pub(crate) weights: Vec<i16>,
}

/// Lanczos3 taps from `from` to `to` samples, each output's weights
/// rounded to 14 bits and corrected on its largest weight to sum exactly.
///
/// With `pad`, each output's window is widened with zero weights to a
/// multiple of four taps when the source is that wide, moving its start
/// back where the window would run past the source's end, so the across
/// pass can take four pixels per load with no tail.
pub(crate) fn fixed_taps(from: u32, to: u32, pad: bool) -> FixedTaps {
    // Within `MAX_REDUCTION` a rounded weight is at most about 21,000, for a source
    // of a few samples, and the correction is under one unit for every two
    // taps: 12,289 at the largest reduction, where a weight is 4.
    fixed_taps_at(from, to, pad, WEIGHT_BITS, false, None).expect("14-bit weights fit an i16")
}

/// [`fixed_taps`] with weights of `bits` fractional bits, stored negated
/// when `negate` (so that a 15-bit one, -32768, fits an `i16`); `None` when
/// a weight does not fit an `i16`. With `whole`, each output's largest
/// weight is stored less one, and its tap's place in the window pushed to
/// `whole`, for a pass that adds that tap once more at a weight of one.
pub(crate) fn fixed_taps_at(
    from: u32,
    to: u32,
    pad: bool,
    bits: i32,
    negate: bool,
    mut whole: Option<&mut Vec<u16>>,
) -> Option<FixedTaps> {
    let len = tap_len(from, to);
    let one = 1i32 << bits;
    let sign = if negate { -1 } else { 1 };
    let padded = len.next_multiple_of(4);
    let stride = if pad && padded <= from as usize {
        padded
    } else {
        len
    };
    let count = to as usize;
    let mut weights = Vec::with_capacity(count * stride);
    let mut moved = Vec::with_capacity(count);
    // One output's weights at a time: no `f64` copy of the whole table.
    let (mut slot, mut fixed) = (vec![0f64; len], vec![0i32; len]);
    for i in 0..count {
        let start = taps_f64_one(from, to, i, &mut slot);
        for (fixed, w) in fixed.iter_mut().zip(&slot) {
            *fixed = (w * f64::from(one)).round() as i32;
        }
        let sum: i32 = fixed.iter().sum();
        let largest = (0..len).max_by_key(|&i| fixed[i].abs()).unwrap_or(0);
        if sum != 0 {
            fixed[largest] += one - sum;
        }
        let new_start = start.min(from as usize - stride);
        let lead = start - new_start;
        if let Some(whole) = whole.as_deref_mut() {
            fixed[largest] -= one;
            whole.push(u16::try_from(lead + largest).ok()?);
        }
        weights.extend(std::iter::repeat_n(0i16, lead));
        for &w in &fixed {
            weights.push(i16::try_from(sign * w).ok()?);
        }
        weights.extend(std::iter::repeat_n(0i16, stride - len - lead));
        moved.push(new_start);
    }
    Some(FixedTaps {
        len: stride,
        starts: moved,
        weights,
    })
}

/// Taps for an across pass that reads a paired row (see `opaque::Paired`): each
/// window starts on an even pixel and is a multiple of [`PAIRED_STEP`] taps,
/// a zero weight leading a window that would start on an odd one, and each
/// pair of weights is one 32-bit lane, the first in the low half, which a
/// kernel broadcasts to the pair's four channels.
// Only the x86-64 kernels read the pairs.
#[cfg_attr(not(target_arch = "x86_64"), allow(dead_code))]
pub(crate) struct PairedTaps {
    pub(crate) len: usize,
    pub(crate) starts: Vec<usize>,
    /// Per output, `len / 2` pairs.
    pub(crate) weights: Vec<i32>,
    /// Pixels the paired row must hold: windows may run past the source's
    /// last pixel onto zeros.
    pub(crate) pixels: usize,
}

/// Paired windows are a multiple of this many taps.
const PAIRED_STEP: usize = 4;

/// Two weights as one 32-bit lane, the first in the low half, as
/// `pmaddwd` takes them.
pub(crate) fn weight_pair(first: i16, second: i16) -> i32 {
    i32::from(first as u16) | (i32::from(second) << 16)
}

/// The same 14-bit Lanczos3 weights as [`fixed_taps`], laid out for the
/// paired across.
pub(crate) fn paired_taps(from: u32, to: u32) -> PairedTaps {
    let taps = fixed_taps(from, to, false);
    let len = (taps.len + 1).next_multiple_of(PAIRED_STEP);
    let mut weights = Vec::with_capacity(taps.starts.len() * len / 2);
    let mut starts = Vec::with_capacity(taps.starts.len());
    let mut pixels = from as usize;
    let mut window = vec![0i16; len];
    for (&start, fixed) in taps.starts.iter().zip(taps.weights.chunks_exact(taps.len)) {
        let even = start & !1;
        window.fill(0);
        window[start - even..][..taps.len].copy_from_slice(fixed);
        for pair in window.as_chunks::<2>().0 {
            weights.push(weight_pair(pair[0], pair[1]));
        }
        starts.push(even);
        pixels = pixels.max(even + len);
    }
    PairedTaps {
        len,
        starts,
        weights,
        pixels,
    }
}
