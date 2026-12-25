//! Lanczos3 in sRGB gamma for opaque pictures, in fixed point.
//!
//! Weights are signed 14-bit fractions (`i16`, one is 16384) whose integer
//! sum per output is exactly 16384, so a flat picture stays flat to the
//! level. The across pass reads the source bytes directly and keeps its
//! sums in an `i16` ring with seven fractional bits (one level is 128),
//! stored less 128 levels, which holds the lobes' overshoot from -128 to
//! 383 levels without clipping. The down pass sums those in `i32` and
//! rounds once to a byte. Opaque pictures need no premultiply.
//!
//! Source rows arrive one at a time through [`OpaqueResize::push`], as RGBA
//! or as RGB. Alpha comes out as 255, so the across pass keeps only the three
//! colour sums, the ring holds three lanes a pixel and the down pass makes
//! three bytes a pixel, spread to RGBA with alpha 255. Only the portable
//! kernel, which reads RGB rows as three bytes a pixel, filters an RGBA
//! row's alpha with the rest, and writes 255 over it.

use crate::{
    Kernel, PixelLayout, ResizeError, ResizeOptions, RgbaImage, SinkError,
    memory::{self, Kind},
    taps::{FixedTaps, PairedTaps, WEIGHT_BITS, fixed_taps, paired_taps},
};

/// Takes the finished rows of one size of an [`OpaqueResize`], so that nothing
/// holds the resized picture. An encoder that takes rows can be one.
pub trait RowSink {
    /// Takes the next row, top first: red, green and blue for each pixel.
    ///
    /// # Errors
    ///
    /// Any error of the sink's own. It stops the resize, whose
    /// [`push`](OpaqueResize::push) then gives it as [`ResizeError::Sink`].
    fn push_row(&mut self, rgb: &[u8]) -> Result<(), SinkError>;
}

/// Where a target's finished rows go.
enum Output<'s> {
    /// Into one RGBA8 picture, alpha 255.
    Picture(Vec<u8>),
    /// To a sink, as they are made. Only for a source pushed as RGB.
    Rows(&'s mut dyn RowSink),
}

impl Output<'_> {
    /// Row `y` of the target, as RGB.
    fn put(&mut self, passes: &Passes, y: usize, rgb: &[u8]) -> Result<(), ResizeError> {
        match self {
            Self::Picture(out) => {
                let row = rgb.len() / 3 * 4;
                (passes.widen)(rgb, &mut out[y * row..][..row]);
                Ok(())
            }
            Self::Rows(sink) => sink.push_row(rgb).map_err(ResizeError::Sink),
        }
    }

    /// The picture, for rows that are made as RGBA.
    fn picture(&mut self) -> &mut [u8] {
        match self {
            Self::Picture(out) => out,
            // `OpaqueResize::with_sinks` takes RGB rows alone, which no kernel
            // makes RGBA of.
            Self::Rows(_) => unreachable!("RGBA rows for a sink"),
        }
    }
}

/// Alpha 255 for a row of RGBA whose source may have had another.
fn fill_alpha(rgba: &mut [u8]) {
    for pixel in rgba.as_chunks_mut::<4>().0 {
        pixel[3] = 255;
    }
}

/// Fractional bits of a ring sample: one level is `1 << RING_BITS`.
pub(crate) const RING_BITS: i32 = 7;
/// Ring samples are stored less 128 levels, so overshoot from -128 to 383
/// levels fits an `i16` at seven fractional bits.
pub(crate) const RING_BIAS: i32 = 128 << RING_BITS;

/// An across pass that first widens each source row once to 16 bits with
/// its pixels paired, pair `j` (pixels `2j` and `2j + 1`) as eight values,
/// channel by channel: `[r0 r1 g0 g1 b0 b1 a0 a1]`. A window then needs no
/// shuffles, only loads and `pmaddwd` against [`PairedTaps`]' weights.
#[derive(Clone, Copy)]
pub(crate) struct Paired {
    /// An RGBA row to its pairs.
    pair4: fn(&[u8], &mut [i16]),
    /// An RGB row to its pairs, the fourth channel left as it is (zero).
    pair3: fn(&[u8], &mut [i16]),
    /// Across from the pairs, keeping four sums per output pixel.
    across4: fn(&PairedTaps, &[i16], &mut [i16]),
    /// Across from the pairs, keeping the first three sums.
    across3: fn(&PairedTaps, &[i16], &mut [i16]),
}

/// A row of `L`-byte pixels to its pairs; channels past `L` are left.
#[cfg_attr(not(any(test, target_arch = "x86_64")), allow(dead_code))]
pub(crate) fn pair_row_scalar<const L: usize>(row: &[u8], out: &mut [i16]) {
    for (x, pixel) in row.as_chunks::<L>().0.iter().enumerate() {
        let base = x / 2 * 8 + (x & 1);
        for (c, &byte) in pixel.iter().enumerate() {
            out[base + 2 * c] = i16::from(byte);
        }
    }
}

/// How a kernel's across pass reads a source row.
#[derive(Clone, Copy)]
pub(crate) enum Across {
    /// Straight from the source bytes.
    Bytes {
        /// RGBA: taps, source row, ring row.
        four: fn(&FixedTaps, &[u8], &mut [i16]),
        /// RGB: taps, source row, ring row.
        three: fn(&FixedTaps, &[u8], &mut [i16]),
    },
    /// From the row paired once.
    #[cfg_attr(not(target_arch = "x86_64"), allow(dead_code))]
    Paired(Paired),
    /// Straight from the source bytes, keeping only the three colour sums
    /// of each output pixel whether the row is RGBA or RGB.
    #[cfg_attr(
        not(any(target_arch = "aarch64", target_arch = "x86_64")),
        allow(dead_code)
    )]
    Colour {
        /// RGBA: taps, source row, ring row.
        four: fn(&FixedTaps, &[u8], &mut [i16]),
        /// RGB: taps, source row, ring row.
        three: fn(&FixedTaps, &[u8], &mut [i16]),
    },
}

/// One kernel's passes, resolved once per resize so that no row decides
/// which code to run.
#[derive(Clone, Copy)]
pub(crate) struct Passes {
    across: Across,
    /// One output row from the ring rows starting at each of `rows`
    /// (offsets into the ring) and their weights.
    #[allow(clippy::type_complexity)]
    pub(crate) down: fn(&[i16], &[usize], &[i16], &mut [u8]),
    /// RGB bytes spread to RGBA with alpha 255.
    widen: fn(&[u8], &mut [u8]),
}

const SCALAR_PASSES: Passes = Passes {
    across: Across::Bytes {
        four: across_scalar::<4>,
        three: across_scalar::<3>,
    },
    down: down_scalar,
    widen: rgb_to_rgba_scalar,
};

impl Kernel {
    /// This kernel's passes; the portable ones for a kernel this host
    /// cannot run.
    pub(crate) fn passes(self) -> Passes {
        match self {
            #[cfg(target_arch = "aarch64")]
            Self::Neon => neon::PASSES,
            #[cfg(target_arch = "x86_64")]
            Self::Sse2 => x86::SSE2,
            #[cfg(target_arch = "x86_64")]
            Self::Ssse3 if crate::kernel::has_ssse3() => x86::SSSE3,
            #[cfg(target_arch = "x86_64")]
            Self::Avx2 if crate::kernel::has_avx2() => x86::AVX2,
            #[cfg(target_arch = "x86_64")]
            Self::AvxVnni if crate::kernel::has_avx_vnni() => x86::AVX_VNNI,
            #[cfg(target_arch = "x86_64")]
            Self::Avx512 if crate::kernel::has_avx512() => x86::AVX512,
            _ => SCALAR_PASSES,
        }
    }
}

pub(crate) fn across_scalar<const L: usize>(taps: &FixedTaps, source: &[u8], out: &mut [i16]) {
    for ((&start, weights), out) in taps
        .starts
        .iter()
        .zip(taps.weights.chunks_exact(taps.len))
        .zip(out.as_chunks_mut::<L>().0)
    {
        *out = across_one::<L>(&source[start * L..][..taps.len * L], weights);
    }
}

/// One output pixel's across sum from its window of `L`-byte pixels.
fn across_one<const L: usize>(pixels: &[u8], weights: &[i16]) -> [i16; L] {
    let mut sum = [0i32; L];
    for (pixel, &w) in pixels.as_chunks::<L>().0.iter().zip(weights) {
        for c in 0..L {
            sum[c] += i32::from(pixel[c]) * i32::from(w);
        }
    }
    sum.map(narrow_ring)
}

/// A 14-bit-weighted sum of bytes to a ring sample, rounded and saturated
/// as NEON's `vqrshrn_n_s32::<7>` does.
pub(crate) fn narrow_ring(sum: i32) -> i16 {
    let shift = WEIGHT_BITS - RING_BITS;
    ((i64::from(sum) - (i64::from(RING_BIAS) << shift) + (1 << (shift - 1))) >> shift)
        .clamp(-32768, 32767) as i16
}

pub(crate) fn down_scalar(ring: &[i16], rows: &[usize], weights: &[i16], out: &mut [u8]) {
    for (x, out) in out.iter_mut().enumerate() {
        *out = down_one(ring, rows, weights, x);
    }
}

fn down_one(ring: &[i16], rows: &[usize], weights: &[i16], x: usize) -> u8 {
    let sum: i32 = rows
        .iter()
        .zip(weights)
        .map(|(&r, &w)| i32::from(ring[r + x]) * i32::from(w))
        .sum();
    narrow_byte(sum)
}

/// A down-pass sum (14 + 7 fractional bits) rounded to a byte.
fn narrow_byte(sum: i32) -> u8 {
    let shift = WEIGHT_BITS + RING_BITS;
    ((i64::from(sum) + (i64::from(RING_BIAS) << WEIGHT_BITS) + (1 << (shift - 1))) >> shift)
        .clamp(0, 255) as u8
}

/// A ring sample straight to a byte, for an axis left at its size.
pub(crate) fn ring_to_byte(sample: i16) -> u8 {
    ((i32::from(sample) + RING_BIAS + (1 << (RING_BITS - 1))) >> RING_BITS).clamp(0, 255) as u8
}

/// RGB bytes spread to RGBA with alpha 255.
pub(crate) fn rgb_to_rgba_scalar(rgb: &[u8], rgba: &mut [u8]) {
    for (from, to) in rgb
        .as_chunks::<3>()
        .0
        .iter()
        .zip(rgba.as_chunks_mut::<4>().0)
    {
        *to = [from[0], from[1], from[2], 255];
    }
}

struct Target<'s> {
    passes: Passes,
    /// Bytes per source pixel.
    source_lanes: usize,
    /// Ring samples per output pixel: three, or four for an RGBA row the
    /// kernel cannot read three lanes from.
    lanes: usize,
    width: usize,
    height: usize,
    across: Option<AcrossTaps>,
    down: Option<FixedTaps>,
    /// Rows filtered across, `width * lanes` samples each, by source row
    /// modulo `ring_rows`.
    ring: Vec<i16>,
    ring_rows: usize,
    /// Each ring row's offset for the output row being made, reused.
    rows: Vec<usize>,
    next: usize,
    /// One RGB output row before it is spread to RGBA; empty for RGBA.
    rgb: Vec<u8>,
    out: Output<'s>,
}

/// A target's across taps, in the layout its kernel reads.
enum AcrossTaps {
    Bytes(FixedTaps),
    Paired(PairedTaps),
}

impl<'s> Target<'s> {
    /// Into a picture, or to `sink` when there is one.
    fn new(
        passes: Passes,
        layout: PixelLayout,
        source: (u32, u32),
        (width, height): (u32, u32),
        sink: Option<&'s mut dyn RowSink>,
    ) -> Self {
        let across = (width != source.0).then(|| match passes.across {
            Across::Bytes { .. } | Across::Colour { .. } => {
                AcrossTaps::Bytes(fixed_taps(source.0, width, true))
            }
            Across::Paired(_) => AcrossTaps::Paired(paired_taps(source.0, width)),
        });
        let down = (height != source.1).then(|| fixed_taps(source.1, height, false));
        let ring_rows = down.as_ref().map_or(1, |taps| taps.len);
        let (width, height) = (width as usize, height as usize);
        let source_lanes = layout.bytes_per_pixel();
        let lanes = match (layout, passes.across) {
            (PixelLayout::Rgba, Across::Bytes { .. }) => 4,
            _ => 3,
        };
        Self {
            passes,
            source_lanes,
            lanes,
            width,
            height,
            across,
            down,
            ring: vec![0; ring_rows * width * lanes],
            ring_rows,
            rows: Vec::with_capacity(ring_rows),
            next: 0,
            rgb: if lanes == 3 {
                vec![0; width * 3]
            } else {
                Vec::new()
            },
            out: match sink {
                Some(sink) => Output::Rows(sink),
                None => Output::Picture(vec![0; width * height * 4]),
            },
        }
    }

    /// Source row `y`: its bytes and its pairs (when the kernel reads
    /// those).
    fn push(&mut self, y: usize, source: &[u8], pairs: &[i16]) -> Result<(), ResizeError> {
        let len = self.width * self.lanes;
        let slot = (y % self.ring_rows) * len;
        let filtered = &mut self.ring[slot..slot + len];
        match (&self.across, self.passes.across) {
            (Some(AcrossTaps::Bytes(taps)), Across::Bytes { four, three }) => {
                if self.lanes == 4 {
                    four(taps, source, filtered)
                } else {
                    three(taps, source, filtered)
                }
            }
            (Some(AcrossTaps::Bytes(taps)), Across::Colour { four, three }) => {
                if self.source_lanes == 4 {
                    four(taps, source, filtered)
                } else {
                    three(taps, source, filtered)
                }
            }
            (Some(AcrossTaps::Paired(taps)), Across::Paired(paired)) => {
                if self.lanes == 4 {
                    (paired.across4)(taps, pairs, filtered)
                } else {
                    (paired.across3)(taps, pairs, filtered)
                }
            }
            // `Target::new` builds the taps in the layout of the kernel's
            // across pass, so no other pairing occurs.
            (Some(_), _) => unreachable!("across taps built for another kernel"),
            (None, _) => {
                for (out, pixel) in filtered
                    .chunks_exact_mut(self.lanes)
                    .zip(source.chunks_exact(self.source_lanes))
                {
                    for (out, &byte) in out.iter_mut().zip(pixel) {
                        *out = ((i32::from(byte) << RING_BITS) - RING_BIAS) as i16;
                    }
                }
            }
        }
        let Some(taps) = &self.down else {
            let row = &self.ring[slot..slot + len];
            if self.lanes == 4 {
                let out = &mut self.out.picture()[y * len..][..len];
                for (out, &sample) in out.iter_mut().zip(row) {
                    *out = ring_to_byte(sample);
                }
                fill_alpha(out);
            } else {
                for (out, &sample) in self.rgb.iter_mut().zip(row) {
                    *out = ring_to_byte(sample);
                }
                self.out.put(&self.passes, y, &self.rgb)?;
            }
            return Ok(());
        };
        while self.next < self.height {
            let start = taps.starts[self.next];
            if start + taps.len > y + 1 {
                break;
            }
            self.rows.clear();
            self.rows
                .extend((start..start + taps.len).map(|r| (r % self.ring_rows) * len));
            let rows = &self.rows;
            let weights = &taps.weights[self.next * taps.len..][..taps.len];
            if self.lanes == 4 {
                let out = &mut self.out.picture()[self.next * len..][..len];
                (self.passes.down)(&self.ring, rows, weights, out);
                fill_alpha(out);
            } else {
                (self.passes.down)(&self.ring, rows, weights, &mut self.rgb);
                self.out.put(&self.passes, self.next, &self.rgb)?;
            }
            self.next += 1;
        }
        Ok(())
    }

    /// The picture, unless its rows went to a sink.
    fn finish(self) -> Option<RgbaImage> {
        let Output::Picture(data) = self.out else {
            return None;
        };
        let (width, height) = (self.width as u32, self.height as u32);
        Some(RgbaImage::new(width, height, data, true))
    }
}

/// A resize of an opaque picture, fed a row at a time, to one or more sizes in
/// one pass.
///
/// No source row is kept after [`push`](Self::push) returns, so a decoder can
/// hand rows over as it makes them. For each size the resize holds the weights,
/// as many filtered rows as its filter is high, and the picture, unless that
/// goes to a [`RowSink`].
///
/// ```
/// use image_resize_turbo::{OpaqueResize, PixelLayout, ResizeOptions};
///
/// let (sizes, options) = ([(32, 24), (16, 12)], ResizeOptions::new());
/// let mut resize = OpaqueResize::new(PixelLayout::Rgb, (64, 48), &sizes, &options)?;
/// for _ in 0..48 {
///     resize.push(&[200, 100, 50].repeat(64))?;
/// }
/// let pictures = resize.finish()?;
/// assert_eq!((pictures[1].width(), pictures[1].height()), (16, 12));
/// assert_eq!(pictures[1].as_bytes()[..4], [200, 100, 50, 255]);
/// # Ok::<(), image_resize_turbo::ResizeError>(())
/// ```
#[must_use = "a resize gives its pictures when it is finished"]
pub struct OpaqueResize<'s> {
    passes: Passes,
    layout: PixelLayout,
    source: (u32, u32),
    pushed: u32,
    /// A sink refused a row, so the targets are no longer at the same row.
    stopped: bool,
    targets: Vec<Target<'s>>,
    /// The current row's pairs, long enough for every target's windows;
    /// empty when unread.
    pairs: Vec<i16>,
}

/// A size to resize to, and where its rows go: a sink, or a picture when
/// there is none.
type SizedTarget<'s> = ((u32, u32), Option<&'s mut dyn RowSink>);

impl<'s> OpaqueResize<'s> {
    /// A resize of a picture of `source` pixels, whose rows will come as
    /// `layout`, to each of `sizes`, all of them a width and a height.
    ///
    /// With [`PixelLayout::Rgba`] the alpha is not used, and is 255 in the
    /// result. [`TranslucentResize`](crate::TranslucentResize) is the resize
    /// for a picture with alpha.
    ///
    /// # Errors
    ///
    /// When a side is zero, a size is too small for the source, or the resize
    /// would hold more than [`ResizeOptions::max_memory`]. Nothing is
    /// allocated before that is known.
    pub fn new(
        layout: PixelLayout,
        source: (u32, u32),
        sizes: &[(u32, u32)],
        options: &ResizeOptions,
    ) -> Result<Self, ResizeError> {
        memory::check(Kind::Opaque, source, sizes.iter().copied(), options)?;
        let targets = sizes.iter().map(|&size| (size, None)).collect();
        Ok(Self::with_targets(layout, source, targets, options))
    }

    /// A resize of a picture whose rows will come as [`PixelLayout::Rgb`],
    /// which hands the finished rows of each size to its sink.
    /// [`finish`](Self::finish) then has no pictures to give.
    ///
    /// # Errors
    ///
    /// Those of [`new`](Self::new).
    pub fn with_sinks(
        source: (u32, u32),
        targets: Vec<((u32, u32), &'s mut dyn RowSink)>,
        options: &ResizeOptions,
    ) -> Result<Self, ResizeError> {
        let sizes = targets.iter().map(|&(size, _)| size);
        memory::check(Kind::OpaqueRows, source, sizes, options)?;
        let targets = targets
            .into_iter()
            .map(|(size, sink)| (size, Some(sink)))
            .collect();
        Ok(Self::with_targets(
            PixelLayout::Rgb,
            source,
            targets,
            options,
        ))
    }

    /// The resize to sizes that [`memory::check`] has passed.
    fn with_targets(
        layout: PixelLayout,
        source: (u32, u32),
        targets: Vec<SizedTarget<'s>>,
        options: &ResizeOptions,
    ) -> Self {
        let passes = options.kernel().passes();
        let targets: Vec<Target<'s>> = targets
            .into_iter()
            .map(|(size, sink)| Target::new(passes, layout, source, size, sink))
            .collect();
        let pixels = targets
            .iter()
            .filter_map(|t| match &t.across {
                Some(AcrossTaps::Paired(taps)) => Some(taps.pixels),
                _ => None,
            })
            .max()
            .unwrap_or(0);
        Self {
            passes,
            layout,
            source,
            pushed: 0,
            stopped: false,
            targets,
            pairs: vec![0; pixels * 4],
        }
    }

    /// Takes the next source row, top first: the bytes of `width` pixels, with
    /// nothing after them.
    ///
    /// # Errors
    ///
    /// When the row has another length, or the source has no more rows. The
    /// resize is then as it was. When a sink refuses a row, its error is
    /// given as [`ResizeError::Sink`], and the resize takes no more rows.
    pub fn push(&mut self, row: &[u8]) -> Result<(), ResizeError> {
        if self.stopped {
            return Err(ResizeError::Stopped);
        }
        let expected = self.source.0 as usize * self.layout.bytes_per_pixel();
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
        if let (false, Across::Paired(paired)) = (self.pairs.is_empty(), self.passes.across) {
            match self.layout {
                PixelLayout::Rgba => (paired.pair4)(row, &mut self.pairs),
                PixelLayout::Rgb => (paired.pair3)(row, &mut self.pairs),
            }
        }
        for target in &mut self.targets {
            if let Err(error) = target.push(self.pushed as usize, row, &self.pairs) {
                self.stopped = true;
                return Err(error);
            }
        }
        self.pushed += 1;
        Ok(())
    }

    /// The resized pictures, in the order of the sizes. A size that went to a
    /// sink has none.
    ///
    /// # Errors
    ///
    /// When source rows are missing, or a sink refused one.
    pub fn finish(self) -> Result<Vec<RgbaImage>, ResizeError> {
        if self.stopped {
            return Err(ResizeError::Stopped);
        }
        if self.pushed != self.source.1 {
            return Err(ResizeError::RowCount {
                expected: self.source.1,
                pushed: self.pushed,
            });
        }
        Ok(self
            .targets
            .into_iter()
            .filter_map(Target::finish)
            .collect())
    }
}

impl std::fmt::Debug for OpaqueResize<'_> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("OpaqueResize")
            .field("layout", &self.layout)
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

/// The passes one at a time, for the tests.
#[cfg(test)]
pub(crate) mod single {
    use super::*;

    /// One source row of `L`-byte pixels from `from` pixels to `to`, filtered
    /// across into ring samples, `L` per output pixel, by `kernel`, through the
    /// same taps and buffers a resize would use. A kernel that keeps only the
    /// colour sums of an RGBA row takes the fourth from the portable kernel.
    pub(crate) fn across<const L: usize>(
        kernel: Kernel,
        from: u32,
        to: u32,
        source: &[u8],
    ) -> Vec<i16> {
        let mut out = vec![0i16; to as usize * L];
        match kernel.passes().across {
            Across::Bytes { four, three } => {
                let taps = fixed_taps(from, to, true);
                if L == 4 {
                    four(&taps, source, &mut out);
                } else {
                    three(&taps, source, &mut out);
                }
            }
            Across::Paired(paired) => {
                let taps = paired_taps(from, to);
                let mut row = vec![0i16; taps.pixels * 4];
                if L == 4 {
                    (paired.pair4)(source, &mut row);
                    (paired.across4)(&taps, &row, &mut out);
                } else {
                    (paired.pair3)(source, &mut row);
                    (paired.across3)(&taps, &row, &mut out);
                }
            }
            Across::Colour { four, three } => {
                let taps = fixed_taps(from, to, true);
                let mut sums = vec![0i16; to as usize * 3];
                if L == 4 {
                    four(&taps, source, &mut sums);
                    out = across::<4>(Kernel::Portable, from, to, source);
                    for (out, sums) in out
                        .as_chunks_mut::<4>()
                        .0
                        .iter_mut()
                        .zip(sums.as_chunks::<3>().0)
                    {
                        out[..3].copy_from_slice(sums);
                    }
                } else {
                    three(&taps, source, &mut sums);
                    out = sums;
                }
            }
        }
        out
    }

    /// A row of `L`-byte pixels to its pairs by `kernel`, or `None` for a
    /// kernel that reads the source bytes.
    pub(crate) fn pair_row<const L: usize>(
        kernel: Kernel,
        row: &[u8],
        out: &mut [i16],
    ) -> Option<()> {
        let Across::Paired(paired) = kernel.passes().across else {
            return None;
        };
        if L == 4 {
            (paired.pair4)(row, out);
        } else {
            (paired.pair3)(row, out);
        }
        Some(())
    }

    /// One output row of bytes filtered down from `weights.len()` ring rows,
    /// by `kernel`.
    pub(crate) fn down(
        kernel: Kernel,
        ring: &[i16],
        rows: &[usize],
        weights: &[i16],
        out: &mut [u8],
    ) {
        (kernel.passes().down)(ring, rows, weights, out)
    }

    /// RGB bytes spread to RGBA with alpha 255, by `kernel`.
    pub(crate) fn widen(kernel: Kernel, rgb: &[u8], rgba: &mut [u8]) {
        (kernel.passes().widen)(rgb, rgba)
    }
}
