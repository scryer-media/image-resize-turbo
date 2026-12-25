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
//! three bytes a pixel, spread to RGBA with alpha 255. A size that is the
//! source's own takes its rows as they are.

use crate::{
    Kernel, PixelLayout, ResizeError, ResizeOptions, RgbaImage, SinkError,
    down::{Accumulate, Down, Finished, accumulate_scalar},
    memory::{self, Kind},
    taps::{FixedTaps, Layout, PairedTaps, WEIGHT_BITS, paired_taps, shared_taps},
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
    /// Into one RGBA8 picture, alpha 255, of as many bytes. It is made when its
    /// first row is.
    Picture { data: Vec<u8>, len: usize },
    /// To a sink, as they are made.
    Rows(&'s mut dyn RowSink),
}

impl Output<'_> {
    /// Row `y` of the target, as RGB.
    fn put(&mut self, passes: &Passes, y: usize, rgb: &[u8]) -> Result<(), ResizeError> {
        match self {
            Self::Picture { data, len } => {
                (passes.widen)(rgb, picture_row(data, *len, y, rgb.len() / 3 * 4));
                Ok(())
            }
            Self::Rows(sink) => sink.push_row(rgb).map_err(ResizeError::Sink),
        }
    }
}

/// Row `y`, of `row` bytes, of a picture of `len` bytes that is made when its
/// first row is.
pub(crate) fn picture_row(data: &mut Vec<u8>, len: usize, y: usize, row: usize) -> &mut [u8] {
    if data.is_empty() {
        *data = vec![0; len];
    }
    &mut data[y * row..][..row]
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
    /// Across from the pairs, keeping four sums per output pixel; the tests
    /// alone look at the fourth.
    #[cfg_attr(not(test), allow(dead_code))]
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
    /// From the row paired once.
    #[cfg_attr(not(target_arch = "x86_64"), allow(dead_code))]
    Paired(Paired),
    /// Straight from the source bytes, keeping only the three colour sums
    /// of each output pixel whether the row is RGBA or RGB.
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
    /// Filtered rows added to a row of sums.
    pub(crate) accumulate: Accumulate,
    /// A row of single samples: taps, source row, ring row.
    pub(crate) plane: fn(&FixedTaps, &[u8], &mut [i16]),
    /// RGB bytes spread to RGBA with alpha 255.
    widen: fn(&[u8], &mut [u8]),
}

impl Passes {
    /// Whether each source row is first converted to pairs, which the resize
    /// then holds.
    pub(crate) fn reads_pairs(&self) -> bool {
        matches!(self.across, Across::Paired(_))
    }
}

const SCALAR_PASSES: Passes = Passes {
    across: Across::Colour {
        four: across_colours_scalar::<4, 3>,
        three: across_scalar::<3>,
    },
    down: down_scalar,
    accumulate: accumulate_scalar,
    plane: across_scalar::<1>,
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
    across_colours_scalar::<L, L>(taps, source, out);
}

/// Across from `B`-byte pixels, keeping the sums of the first `L` bytes.
fn across_colours_scalar<const B: usize, const L: usize>(
    taps: &FixedTaps,
    source: &[u8],
    out: &mut [i16],
) {
    for ((start, weights), out) in taps.windows().zip(out.as_chunks_mut::<L>().0) {
        *out = across_one::<B, L>(&source[start * B..][..taps.len * B], weights);
    }
}

/// One output pixel's across sums from its window of `B`-byte pixels.
fn across_one<const B: usize, const L: usize>(pixels: &[u8], weights: &[i16]) -> [i16; L] {
    let mut sum = [0i32; L];
    for (pixel, &w) in pixels.as_chunks::<B>().0.iter().zip(weights) {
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

/// A ring sample straight to a byte, for a height left as it is.
fn ring_to_byte(sample: i16) -> u8 {
    ((i32::from(sample) + RING_BIAS + (1 << (RING_BITS - 1))) >> RING_BITS).clamp(0, 255) as u8
}

/// A source row to ring samples, for a width left as it is: the first `L` bytes
/// of each of its `B`-byte pixels.
pub(crate) fn bytes_to_ring<const B: usize, const L: usize>(source: &[u8], ring: &mut [i16]) {
    for (out, pixel) in ring
        .as_chunks_mut::<L>()
        .0
        .iter_mut()
        .zip(source.as_chunks::<B>().0)
    {
        for (out, &byte) in out.iter_mut().zip(pixel) {
            *out = ((i32::from(byte) << RING_BITS) - RING_BIAS) as i16;
        }
    }
}

/// A finished row of ring samples or sums to bytes.
pub(crate) fn finish_row(passes: &Passes, finished: Finished<'_>, out: &mut [u8]) {
    match finished {
        Finished::Row(row) => {
            for (out, &sample) in out.iter_mut().zip(row) {
                *out = ring_to_byte(sample);
            }
        }
        // `whole` is for weights above one, which 14 bits leave room for.
        Finished::Window {
            ring,
            rows,
            weights,
            whole: _,
        } => (passes.down)(ring, rows, weights, out),
        Finished::Sums(sums) => {
            // The arithmetic of `narrow_byte`, whose sums an `i32` holds with
            // all that is added to them, as the vector down passes rely on.
            const ADD: i32 = (RING_BIAS << WEIGHT_BITS) + (1 << (WEIGHT_BITS + RING_BITS - 1));
            for (out, &sum) in out.iter_mut().zip(&*sums) {
                *out = ((sum + ADD) >> (WEIGHT_BITS + RING_BITS)).clamp(0, 255) as u8;
            }
        }
    }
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

/// The first three bytes of each RGBA pixel.
fn rgba_to_rgb(rgba: &[u8], rgb: &mut [u8]) {
    for (to, from) in rgb
        .as_chunks_mut::<3>()
        .0
        .iter_mut()
        .zip(rgba.as_chunks::<4>().0)
    {
        *to = [from[0], from[1], from[2]];
    }
}

pub(crate) struct Target<'s> {
    layout: PixelLayout,
    width: usize,
    height: usize,
    /// None when the width stays.
    across: Option<AcrossTaps>,
    /// None when the size is the source's own.
    down: Option<Down>,
    /// One RGB output row, unless every row of the source is one.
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
        passes: &Passes,
        layout: PixelLayout,
        source: (u32, u32),
        size: (u32, u32),
        sink: Option<&'s mut dyn RowSink>,
    ) -> Self {
        let across = (size.0 != source.0).then(|| match passes.across {
            Across::Colour { .. } => {
                AcrossTaps::Bytes(shared_taps(source.0, size.0, Layout::Fours))
            }
            Across::Paired(_) => AcrossTaps::Paired(paired_taps(source.0, size.0)),
        });
        let (width, height) = (size.0 as usize, size.1 as usize);
        let down =
            (size != source).then(|| Down::new((source.1, size.1), width * 3, WEIGHT_BITS, false));
        let as_it_is = down.is_none() && layout == PixelLayout::Rgb;
        Self {
            layout,
            width,
            height,
            across,
            down,
            rgb: vec![0; if as_it_is { 0 } else { width * 3 }],
            out: match sink {
                Some(sink) => Output::Rows(sink),
                None => Output::Picture {
                    data: Vec::new(),
                    len: width * height * 4,
                },
            },
        }
    }

    /// Source row `y`: its bytes and its pairs (when the kernel reads
    /// those).
    fn push(
        &mut self,
        passes: &Passes,
        y: usize,
        source: &[u8],
        pairs: &[i16],
    ) -> Result<(), ResizeError> {
        let Self { rgb, out, .. } = self;
        let Some(down) = &mut self.down else {
            return match self.layout {
                PixelLayout::Rgb => out.put(passes, y, source),
                PixelLayout::Rgba => {
                    rgba_to_rgb(source, rgb);
                    out.put(passes, y, rgb)
                }
            };
        };
        let filtered = down.slot();
        match (&self.across, passes.across, self.layout) {
            (Some(AcrossTaps::Bytes(taps)), Across::Colour { four, .. }, PixelLayout::Rgba) => {
                four(taps, source, filtered);
            }
            (Some(AcrossTaps::Bytes(taps)), Across::Colour { three, .. }, PixelLayout::Rgb) => {
                three(taps, source, filtered);
            }
            (Some(AcrossTaps::Paired(taps)), Across::Paired(paired), _) => {
                (paired.across3)(taps, pairs, filtered);
            }
            // `Target::new` builds the taps in the layout of the kernel's
            // across pass, so no other pairing occurs.
            (Some(_), ..) => unreachable!("across taps built for another kernel"),
            (None, _, PixelLayout::Rgba) => bytes_to_ring::<4, 3>(source, filtered),
            (None, _, PixelLayout::Rgb) => bytes_to_ring::<3, 3>(source, filtered),
        }
        down.push(passes.accumulate, |y, finished| {
            finish_row(passes, finished, rgb);
            out.put(passes, y, rgb)
        })
    }

    /// The picture, unless its rows went to a sink.
    fn finish(self) -> Option<RgbaImage> {
        let Output::Picture { data, .. } = self.out else {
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
/// a few rows, at most as many as its filter is high, and the picture, unless
/// that goes to a [`RowSink`].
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
        Self::with_sinks_for(PixelLayout::Rgb, source, targets, options)
    }

    /// [`with_sinks`](Self::with_sinks) for a picture whose rows will come as
    /// `layout`, so that a source of RGBA needs no copy of each row as RGB.
    /// The alpha is not used, and the sinks are given RGB for either.
    ///
    /// # Errors
    ///
    /// Those of [`new`](Self::new).
    ///
    /// ```
    /// use image_resize_turbo::{OpaqueResize, PixelLayout, ResizeOptions, RowSink, SinkError};
    ///
    /// struct Rows(usize);
    /// impl RowSink for Rows {
    ///     fn push_row(&mut self, rgb: &[u8]) -> Result<(), SinkError> {
    ///         assert_eq!(rgb, [200, 100, 50].repeat(32));
    ///         self.0 += 1;
    ///         Ok(())
    ///     }
    /// }
    ///
    /// let mut rows = Rows(0);
    /// let targets: Vec<((u32, u32), &mut dyn RowSink)> = vec![((32, 24), &mut rows)];
    /// let options = ResizeOptions::new();
    /// let mut resize =
    ///     OpaqueResize::with_sinks_for(PixelLayout::Rgba, (64, 48), targets, &options)?;
    /// for _ in 0..48 {
    ///     resize.push(&[200, 100, 50, 255].repeat(64))?;
    /// }
    /// resize.finish()?;
    /// assert_eq!(rows.0, 24);
    /// # Ok::<(), image_resize_turbo::ResizeError>(())
    /// ```
    pub fn with_sinks_for(
        layout: PixelLayout,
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
        Ok(Self::with_targets(layout, source, targets, options))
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
            .map(|(size, sink)| Target::new(&passes, layout, source, size, sink))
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
            if let Err(error) = target.push(&self.passes, self.pushed as usize, row, &self.pairs) {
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
                let taps = shared_taps(from, to, Layout::Fours);
                if L == 4 {
                    let mut sums = vec![0i16; to as usize * 3];
                    four(&taps, source, &mut sums);
                    across_scalar::<4>(&taps, source, &mut out);
                    for (out, sums) in out
                        .as_chunks_mut::<4>()
                        .0
                        .iter_mut()
                        .zip(sums.as_chunks::<3>().0)
                    {
                        out[..3].copy_from_slice(sums);
                    }
                } else {
                    three(&taps, source, &mut out);
                }
            }
        }
        out
    }

    /// One row of single samples from `from` to `to`, by `kernel`.
    pub(crate) fn plane(kernel: Kernel, from: u32, to: u32, source: &[u8]) -> Vec<i16> {
        let mut out = vec![0i16; to as usize];
        (kernel.passes().plane)(&shared_taps(from, to, Layout::Fours), source, &mut out);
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
