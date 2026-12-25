//! Lanczos3 in sRGB gamma for pictures with alpha, in fixed point,
//! premultiplied.
//!
//! Each source row is premultiplied once into 16-bit lanes on one scale:
//! colour times alpha (`c * a`, up to 65025) and alpha times 255, both
//! stored less 32768 so that they fit an `i16`. Weights are 15-bit
//! fractions stored negated, so that a whole one (-32768) fits an `i16`;
//! 14 bits, as the opaque resize uses, put colours under an alpha of one
//! or two levels up to four levels off. On an axis with a weight above
//! one, which only enlarging or a near-equal size gives, each output's
//! largest weight is stored less one and its tap added once more whole, so
//! every weight keeps 15 bits. Because every output's weights sum
//! exactly to one, the lanes' offset passes through each pass as a
//! constant. The across pass rounds its sums to 1/128 of a unit of `c * a`
//! and keeps them in the ring as two `i16` halves: a coarse sample of two
//! units, which holds the lobes' overshoot of either sign, and the eight
//! bits below it. A ring of whole two-unit steps puts colours under an
//! alpha of one level two or three levels off. The down pass sums each half
//! in `i32` and adds the fine sum, rounded, at the coarse scale, which is
//! the premultiplied value at 14 fractional bits; un-premultiplying divides
//! each colour, clamped to `[0, alpha]`, by alpha in `f32`, which every
//! kernel does with the same correctly rounded operations, so every kernel
//! gives the same bytes. A pixel whose alpha sums to zero or less comes out
//! as zeros.

use crate::{
    Kernel, ResizeError, ResizeOptions, RgbaImage,
    memory::{self, Kind},
    taps::{FixedTaps, fixed_taps_at},
};

/// Fractional bits of a weight: one is `-(1 << WEIGHT_BITS)`, negated.
const WEIGHT_BITS: i32 = 15;
/// Premultiplied lanes are stored less this, to fit an `i16`.
const LANE_BIAS: i32 = 32768;
/// Coarse ring samples are a premultiplied sum halved, stored less this.
const RING_BIAS: i32 = LANE_BIAS / 2;
/// Bits of the fine ring half, below one coarse step.
const FINE_BITS: i32 = 8;
/// A down sum subtracted from this is the premultiplied value at 14
/// fractional bits (the negated weights flip its sign).
const DOWN_BIAS: i32 = RING_BIAS << WEIGHT_BITS;
/// Fractional bits of a down result in units of `c * a`.
const DOWN_BITS: i32 = WEIGHT_BITS - 1;
/// Full alpha in a down result: 255 * 255 at 14 fractional bits.
const FULL: i32 = 65025 << DOWN_BITS;

/// Lanczos3 taps for this resize: 15-bit weights, negated.
pub(super) struct AlphaTaps {
    pub(super) taps: FixedTaps,
    /// Empty, or per output the place in its window of the tap whose weight
    /// is stored less one, when a weight above one would not fit an `i16`.
    pub(super) whole: Vec<u16>,
}

pub(super) fn alpha_taps(from: u32, to: u32, pad: bool) -> AlphaTaps {
    if let Some(taps) = fixed_taps_at(from, to, pad, WEIGHT_BITS, true, None) {
        return AlphaTaps {
            taps,
            whole: Vec::new(),
        };
    }
    let mut whole = Vec::with_capacity(to as usize);
    let taps = fixed_taps_at(from, to, pad, WEIGHT_BITS, true, Some(&mut whole))
        // Only a window of a few samples has a weight above one, and its
        // largest is about 1.28, within `MAX_REDUCTION`.
        .expect("weights less one fit an i16");
    AlphaTaps { taps, whole }
}

/// A tap's value at a whole (negated) weight, as an across or down sum
/// adds it. Sums wrap: with a whole tap their parts can pass `i32`, but
/// every complete sum fits.
fn whole_tap(value: i16) -> i32 {
    -(i32::from(value) << WEIGHT_BITS)
}

/// One kernel's passes for premultiplied pictures, resolved once per
/// resize.
#[derive(Clone, Copy)]
pub(super) struct AlphaPasses {
    /// A straight RGBA row to premultiplied lanes, less [`LANE_BIAS`].
    pub(super) premultiply: fn(&[u8], &mut [i16]),
    /// Premultiplied lanes across into a ring row: the coarse halves, then
    /// the fine ones; `whole` as in [`AlphaTaps`].
    pub(super) across: fn(&FixedTaps, &[u16], &[i16], &mut [i16]),
    /// One row of down sums from the ring rows at each of `rows` and their
    /// weights, plus the ring row at `whole` at a weight of one; each ring
    /// row holds the coarse halves of the row's width, then the fine ones.
    #[allow(clippy::type_complexity)]
    pub(super) down: fn(&[i16], &[usize], &[i16], Option<usize>, &mut [i32]),
    /// Down sums to straight RGBA bytes.
    pub(super) unpremultiply: fn(&[i32], &mut [u8]),
}

pub(super) const SCALAR: AlphaPasses = AlphaPasses {
    premultiply: premultiply_scalar,
    across: across_scalar,
    down: down_scalar,
    unpremultiply: unpremultiply_scalar,
};

impl Kernel {
    /// This kernel's premultiplied passes; the portable ones for a kernel
    /// this host cannot run.
    pub(super) fn alpha_passes(self) -> AlphaPasses {
        match self {
            #[cfg(target_arch = "aarch64")]
            Self::Neon => neon::PASSES,
            // SSSE3 adds nothing these passes use.
            #[cfg(target_arch = "x86_64")]
            Self::Sse2 | Self::Ssse3 => x86::SSE2,
            // AVX-VNNI's and AVX-512's own kernels are not used here.
            #[cfg(target_arch = "x86_64")]
            Self::Avx2 | Self::AvxVnni | Self::Avx512 if crate::kernel::has_avx2() => x86::AVX2,
            _ => SCALAR,
        }
    }
}

pub(super) fn premultiply_scalar(rgba: &[u8], out: &mut [i16]) {
    for (pixel, out) in rgba
        .as_chunks::<4>()
        .0
        .iter()
        .zip(out.as_chunks_mut::<4>().0)
    {
        let a = i32::from(pixel[3]);
        *out = [
            i32::from(pixel[0]) * a,
            i32::from(pixel[1]) * a,
            i32::from(pixel[2]) * a,
            a * 255,
        ]
        .map(|v| (v - LANE_BIAS) as i16);
    }
}

pub(super) fn across_scalar(taps: &FixedTaps, whole: &[u16], lanes: &[i16], out: &mut [i16]) {
    let (coarse, fine) = out.split_at_mut(out.len() / 2);
    for (i, (((&start, weights), coarse), fine)) in taps
        .starts
        .iter()
        .zip(taps.weights.chunks_exact(taps.len))
        .zip(coarse.as_chunks_mut::<4>().0)
        .zip(fine.as_chunks_mut::<4>().0)
        .enumerate()
    {
        let window = &lanes[start * 4..][..taps.len * 4];
        let mut sum = [0i32; 4];
        if let Some(&k) = whole.get(i) {
            for c in 0..4 {
                sum[c] = whole_tap(window[usize::from(k) * 4 + c]);
            }
        }
        for (pixel, &w) in window.as_chunks::<4>().0.iter().zip(weights) {
            for c in 0..4 {
                sum[c] = sum[c].wrapping_add(i32::from(pixel[c]) * i32::from(w));
            }
        }
        for c in 0..4 {
            (coarse[c], fine[c]) = split_ring(sum[c]);
        }
    }
}

/// An across sum (negated weights on biased lanes) to its ring halves:
/// negated and rounded to a fine step, then the coarse half saturated as
/// `packssdw` does and the fine half the eight bits below it. A fine step
/// is the sum less its weights' 15 bits, one bit for the halving, and the
/// fine bits.
pub(super) fn split_ring(sum: i32) -> (i16, i16) {
    const SHIFT: i32 = WEIGHT_BITS + 1 - FINE_BITS;
    let steps = ((1 << (SHIFT - 1)) - sum) >> SHIFT;
    (
        (steps >> FINE_BITS).clamp(-32768, 32767) as i16,
        (steps & ((1 << FINE_BITS) - 1)) as i16,
    )
}

/// A down row's coarse and fine sums to one down sum.
pub(super) fn join_sums(coarse: i32, fine: i32) -> i32 {
    coarse + ((fine + (1 << (FINE_BITS - 1))) >> FINE_BITS)
}

pub(super) fn down_scalar(
    ring: &[i16],
    rows: &[usize],
    weights: &[i16],
    whole: Option<usize>,
    out: &mut [i32],
) {
    down_from(ring, rows, weights, whole, out, 0);
}

/// [`down_scalar`] from column `x` on, for a kernel's last columns.
fn down_from(
    ring: &[i16],
    rows: &[usize],
    weights: &[i16],
    whole: Option<usize>,
    out: &mut [i32],
    x: usize,
) {
    let len = out.len();
    for (x, out) in out.iter_mut().enumerate().skip(x) {
        let (mut coarse, mut fine) = whole.map_or((0, 0), |r| {
            (whole_tap(ring[r + x]), whole_tap(ring[r + len + x]))
        });
        for (&r, &w) in rows.iter().zip(weights) {
            coarse = coarse.wrapping_add(i32::from(ring[r + x]) * i32::from(w));
            fine = fine.wrapping_add(i32::from(ring[r + len + x]) * i32::from(w));
        }
        *out = join_sums(coarse, fine);
    }
}

pub(super) fn unpremultiply_scalar(sums: &[i32], out: &mut [u8]) {
    for (sum, out) in sums
        .as_chunks::<4>()
        .0
        .iter()
        .zip(out.as_chunks_mut::<4>().0)
    {
        *out = unpremultiply_one(*sum);
    }
}

/// One pixel's down sums to straight bytes.
pub(super) fn unpremultiply_one(sum: [i32; 4]) -> [u8; 4] {
    let alpha = (DOWN_BIAS - sum[3]).clamp(0, FULL);
    if alpha == 0 {
        return [0; 4];
    }
    let a = alpha as f32;
    let level = |c: i32| {
        let colour = (DOWN_BIAS - c).clamp(0, alpha) as f32;
        ((colour * 255.0) / a + 0.5).min(255.0) as u8
    };
    [
        level(sum[0]),
        level(sum[1]),
        level(sum[2]),
        (a * (1.0 / 4_177_920.0) + 0.5) as u8,
    ]
}

/// Ring halves straight to a down sum, for an axis left at its size: the
/// sums of one whole (negated) weight.
fn ring_to_sum(coarse: i16, fine: i16) -> i32 {
    join_sums(
        -(i32::from(coarse) << WEIGHT_BITS),
        -(i32::from(fine) << WEIGHT_BITS),
    )
}

struct Target {
    passes: AlphaPasses,
    width: usize,
    height: usize,
    across: Option<AlphaTaps>,
    down: Option<AlphaTaps>,
    /// Rows filtered across, `width * 4` coarse then as many fine samples
    /// each, by source row modulo `ring_rows`.
    ring: Vec<i16>,
    ring_rows: usize,
    /// Each ring row's offset for the output row being made, reused.
    rows: Vec<usize>,
    next: usize,
    /// One output row of down sums before un-premultiplying.
    sums: Vec<i32>,
    out: Vec<u8>,
}

impl Target {
    fn new(passes: AlphaPasses, source: (u32, u32), (width, height): (u32, u32)) -> Self {
        let across = (width != source.0).then(|| alpha_taps(source.0, width, true));
        let down = (height != source.1).then(|| alpha_taps(source.1, height, false));
        let ring_rows = down.as_ref().map_or(1, |down| down.taps.len);
        let (width, height) = (width as usize, height as usize);
        Self {
            passes,
            width,
            height,
            across,
            down,
            ring: vec![0; ring_rows * width * 8],
            ring_rows,
            rows: Vec::with_capacity(ring_rows),
            next: 0,
            sums: vec![0; width * 4],
            out: vec![0; width * height * 4],
        }
    }

    fn push(&mut self, y: usize, lanes: &[i16]) {
        let len = self.width * 4;
        let slot = (y % self.ring_rows) * len * 2;
        let filtered = &mut self.ring[slot..slot + len * 2];
        match &self.across {
            Some(across) => (self.passes.across)(&across.taps, &across.whole, lanes, filtered),
            None => {
                let (coarse, fine) = filtered.split_at_mut(len);
                for ((coarse, fine), &lane) in coarse.iter_mut().zip(fine).zip(lanes) {
                    (*coarse, *fine) = split_ring(whole_tap(lane));
                }
            }
        }
        let Some(AlphaTaps { taps, whole }) = &self.down else {
            let (coarse, fine) = self.ring[slot..slot + len * 2].split_at(len);
            for ((sum, &coarse), &fine) in self.sums.iter_mut().zip(coarse).zip(fine) {
                *sum = ring_to_sum(coarse, fine);
            }
            (self.passes.unpremultiply)(&self.sums, &mut self.out[y * len..][..len]);
            return;
        };
        while self.next < self.height {
            let start = taps.starts[self.next];
            if start + taps.len > y + 1 {
                break;
            }
            self.rows.clear();
            self.rows
                .extend((start..start + taps.len).map(|r| (r % self.ring_rows) * len * 2));
            let weights = &taps.weights[self.next * taps.len..][..taps.len];
            let whole = whole.get(self.next).map(|&k| self.rows[usize::from(k)]);
            (self.passes.down)(&self.ring, &self.rows, weights, whole, &mut self.sums);
            (self.passes.unpremultiply)(&self.sums, &mut self.out[self.next * len..][..len]);
            self.next += 1;
        }
    }

    fn finish(self) -> RgbaImage {
        RgbaImage::new(self.width as u32, self.height as u32, self.out, false)
    }
}

/// A resize of a picture with alpha, fed a row at a time, to one or more sizes
/// in one pass.
///
/// The colours are multiplied by the alpha for the resize and divided by it
/// afterwards, so the colour of a transparent pixel does not show in its
/// neighbours. A pixel that comes out fully transparent is all zeros.
///
/// No source row is kept after [`push`](Self::push) returns. For each size the
/// resize holds the weights, as many filtered rows as its filter is high, and
/// the picture.
///
/// ```
/// use image_resize_turbo::{ResizeOptions, TranslucentResize};
///
/// let mut resize = TranslucentResize::new((64, 48), &[(32, 24)], &ResizeOptions::new())?;
/// for _ in 0..48 {
///     resize.push(&[200, 100, 50, 128].repeat(64))?;
/// }
/// let small = &resize.finish()?[0];
/// assert_eq!(small.as_bytes()[..4], [200, 100, 50, 128]);
/// # Ok::<(), image_resize_turbo::ResizeError>(())
/// ```
#[must_use = "a resize gives its pictures when it is finished"]
pub struct TranslucentResize {
    passes: AlphaPasses,
    source: (u32, u32),
    pushed: u32,
    targets: Vec<Target>,
    /// The current row premultiplied.
    lanes: Vec<i16>,
}

impl TranslucentResize {
    /// A resize of a picture of `source` pixels to each of `sizes`, all of
    /// them a width and a height.
    ///
    /// # Errors
    ///
    /// When a side is zero, a size is too small for the source, or the resize
    /// would hold more than [`ResizeOptions::max_memory`]. Nothing is
    /// allocated before that is known.
    pub fn new(
        source: (u32, u32),
        sizes: &[(u32, u32)],
        options: &ResizeOptions,
    ) -> Result<Self, ResizeError> {
        memory::check(Kind::Alpha, source, sizes.iter().copied(), options)?;
        let passes = options.kernel().alpha_passes();
        Ok(Self {
            passes,
            source,
            pushed: 0,
            targets: sizes
                .iter()
                .map(|&size| Target::new(passes, source, size))
                .collect(),
            lanes: vec![0; source.0 as usize * 4],
        })
    }

    /// Takes the next source row, top first: `width * 4` bytes of red, green,
    /// blue and alpha, the colours not multiplied by the alpha.
    ///
    /// # Errors
    ///
    /// When the row has another length, or the source has no more rows. The
    /// resize is then as it was.
    pub fn push(&mut self, row: &[u8]) -> Result<(), ResizeError> {
        let expected = self.source.0 as usize * 4;
        if row.len() != expected {
            return Err(ResizeError::RowLength {
                expected,
                actual: row.len(),
            });
        }
        if self.pushed == self.source.1 {
            return Err(ResizeError::RowCount {
                expected: self.source.1,
                pushed: self.pushed.saturating_add(1),
            });
        }
        (self.passes.premultiply)(row, &mut self.lanes);
        for target in &mut self.targets {
            target.push(self.pushed as usize, &self.lanes);
        }
        self.pushed += 1;
        Ok(())
    }

    /// The resized pictures, in the order of the sizes.
    ///
    /// # Errors
    ///
    /// When source rows are missing.
    pub fn finish(self) -> Result<Vec<RgbaImage>, ResizeError> {
        if self.pushed != self.source.1 {
            return Err(ResizeError::RowCount {
                expected: self.source.1,
                pushed: self.pushed,
            });
        }
        Ok(self.targets.into_iter().map(Target::finish).collect())
    }
}

impl std::fmt::Debug for TranslucentResize {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("TranslucentResize")
            .field("source", &self.source)
            .field("pushed", &self.pushed)
            .field("sizes", &self.targets.len())
            .finish_non_exhaustive()
    }
}

#[cfg(target_arch = "aarch64")]
mod neon;
#[cfg(target_arch = "x86_64")]
mod x86;
