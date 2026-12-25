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
///
/// Where the ratio of the two sizes makes the windows repeat, each one that
/// differs is held once: after `head` windows come `period` of them that are
/// used `repeats` times more, each time `step` source samples further on, and
/// then the rest. With no repeats there is a window for each output.
pub(crate) struct FixedTaps {
    pub(crate) len: usize,
    pub(crate) starts: Vec<usize>,
    pub(crate) weights: Vec<i16>,
    pub(crate) repeat: Repeat,
}

/// How the windows of a table repeat; see [`FixedTaps`].
#[derive(Clone, Copy, Default)]
pub(crate) struct Repeat {
    head: usize,
    period: usize,
    step: usize,
    repeats: usize,
}

impl Repeat {
    /// The outputs of a table that holds `held` windows.
    pub(crate) fn outputs(self, held: usize) -> usize {
        held + self.period * self.repeats
    }

    /// For each output in turn, the place of its window in a table that holds
    /// `held`, and what its start is moved by.
    pub(crate) fn places(self, held: usize) -> impl Iterator<Item = (usize, usize)> {
        let wrap = self.head + self.period;
        let (mut place, mut moved, mut left) = (0, 0, self.repeats);
        std::iter::from_fn(move || {
            if place == wrap {
                if left > 0 {
                    left -= 1;
                    place = self.head;
                    moved += self.step;
                } else {
                    moved = 0;
                }
            }
            let now = (place, moved);
            place += 1;
            (now.0 < held).then_some(now)
        })
    }
}

impl FixedTaps {
    /// The outputs of the axis.
    pub(crate) fn outputs(&self) -> usize {
        self.repeat.outputs(self.starts.len())
    }

    /// Each output's first source sample and its weights.
    #[inline]
    pub(crate) fn windows(&self) -> impl Iterator<Item = (usize, &[i16])> {
        self.placed_windows()
            .map(|(_, start, weights)| (start, weights))
    }

    /// [`windows`](Self::windows), each with its place in the table.
    #[inline]
    pub(crate) fn placed_windows(&self) -> Windows<'_, i16> {
        Windows::new(&self.starts, &self.weights, self.len, self.repeat)
    }
}

/// The windows of a table, as [`Repeat::places`] says: for each output, the
/// place in the table, the first source sample and the weights.
///
/// An across pass takes one for every output pixel of every source row, so this
/// goes along the table in runs, and does no more than that within one.
pub(crate) struct Windows<'a, T> {
    starts: &'a [usize],
    weights: &'a [T],
    /// Weights of a window.
    len: usize,
    repeat: Repeat,
    /// The rest of the run, the place it is at, and what its starts are moved
    /// by.
    run: std::iter::Zip<std::slice::Iter<'a, usize>, std::slice::ChunksExact<'a, T>>,
    place: usize,
    moved: usize,
}

impl<'a, T> Windows<'a, T> {
    #[inline]
    fn new(starts: &'a [usize], weights: &'a [T], len: usize, repeat: Repeat) -> Self {
        let first = repeat.head + repeat.period;
        Self {
            starts,
            weights,
            len,
            repeat,
            run: starts[..first]
                .iter()
                .zip(weights[..first * len].chunks_exact(len)),
            place: 0,
            moved: 0,
        }
    }

    /// The next run, if there is one: the windows that repeat, or those after
    /// them.
    fn next_run(&mut self) -> bool {
        let Repeat {
            head,
            period,
            step,
            repeats,
        } = self.repeat;
        let end = if repeats > 0 {
            self.repeat.repeats -= 1;
            self.moved += step;
            self.place = head;
            head + period
        } else {
            self.moved = 0;
            self.starts.len()
        };
        self.run = self.starts[self.place..end]
            .iter()
            .zip(self.weights[self.place * self.len..end * self.len].chunks_exact(self.len));
        self.place < end
    }
}

impl<'a, T> Iterator for Windows<'a, T> {
    type Item = (usize, usize, &'a [T]);

    #[inline]
    fn next(&mut self) -> Option<Self::Item> {
        loop {
            if let Some((&start, weights)) = self.run.next() {
                let place = self.place;
                self.place += 1;
                return Some((place, start + self.moved, weights));
            }
            if !self.next_run() {
                return None;
            }
        }
    }
}

/// The source samples whose weight for output `i` is not zero, from the first
/// to the one after the last. A sample counts when its centre is less than
/// three lobes from the output's, which whole numbers tell exactly.
pub(crate) fn window(from: u32, to: u32, i: usize) -> (usize, usize) {
    let (from, to, i) = (i128::from(from), i128::from(to), i as i128);
    let (centre, reach) = ((2 * i + 1) * from, 6 * from.max(to));
    // Sample `x` is centred on `(2 * x + 1) * to` on this scale.
    let first = (centre - reach - to).div_euclid(2 * to) + 1;
    let end = -(to - centre - reach).div_euclid(2 * to);
    (first.max(0) as usize, end.min(from) as usize)
}

/// The most samples in a [`window`].
pub(crate) fn window_len(from: u32, to: u32) -> usize {
    let reach = 6 * u64::from(from.max(to));
    reach.div_ceil(u64::from(to)).min(u64::from(from)) as usize
}

/// Makes the weights of one output at a time.
pub(crate) struct Weights {
    from: u32,
    to: u32,
    bits: i32,
    negate: bool,
    /// One window as `f64`, reused.
    slot: Vec<f64>,
}

/// A weight that does not fit an `i16`.
pub(crate) struct TooLarge;

impl Weights {
    /// Weights of `bits` fractional bits, stored negated when `negate`.
    pub(crate) fn new(from: u32, to: u32, bits: i32, negate: bool) -> Self {
        Self {
            from,
            to,
            bits,
            negate,
            slot: vec![0.0; tap_len(from, to)],
        }
    }

    /// The weights of output `i` for the source samples from `start` on, over
    /// `out`: those of [`fixed_taps_at`], which are zero outside a [`window`].
    /// With `less_one`, the largest is stored less one. Gives the place of the
    /// largest in `out`.
    pub(crate) fn make(
        &mut self,
        i: usize,
        start: usize,
        less_one: bool,
        out: &mut [i16],
    ) -> Result<usize, TooLarge> {
        let one = 1i32 << self.bits;
        let first = taps_f64_one(self.from, self.to, i, &mut self.slot);
        let mut sum = 0;
        let (mut largest, mut most) = (0, 0);
        for (place, w) in self.slot.iter_mut().enumerate() {
            // Whole numbers of at most 17 bits, which `f64` holds as they are.
            *w = (*w * f64::from(one)).round();
            let fixed = *w as i32;
            sum += fixed;
            // The last of those that are equal.
            if fixed.abs() >= most {
                (largest, most) = (place, fixed.abs());
            }
        }
        if sum != 0 {
            self.slot[largest] += f64::from(one - sum);
        }
        if less_one {
            self.slot[largest] -= f64::from(one);
        }
        let sign = if self.negate { -1 } else { 1 };
        out.fill(0);
        for (place, &w) in self.slot.iter().enumerate() {
            let w = w as i32;
            if w != 0 {
                let place = first + place - start;
                out[place] = i16::try_from(sign * w).map_err(|_| TooLarge)?;
            }
        }
        Ok(first + largest - start)
    }
}

/// Which windows a pass can take, and how they may repeat.
#[derive(Clone, Copy, PartialEq, Eq)]
pub(crate) enum Layout {
    /// Windows of a multiple of four taps when the source is that wide, so
    /// that a pass can take four pixels at a time with no tail.
    Fours,
    /// Windows as they are, of which one that starts on an even sample is
    /// repeated only on even ones.
    #[cfg_attr(not(target_arch = "x86_64"), allow(dead_code))]
    Even,
}

/// The fewest windows that are repeated together.
const SHORTEST_RUN: usize = 8;

/// Where the outputs of an axis repeat: after how many outputs, by how many
/// samples, and the outputs from the first whose window lies inside the source
/// to the one after the last.
fn repeat_of(from: u32, to: u32, len: usize, layout: Layout) -> (usize, usize, usize, usize) {
    let common = gcd(from, to);
    let (mut period, mut step) = ((to / common) as usize, (from / common) as usize);
    if layout == Layout::Even && !step.is_multiple_of(2) {
        (period, step) = (period * 2, step * 2);
    }
    // Short runs of windows are held a few times over: a pass goes along one
    // faster than from one to the next.
    let times = SHORTEST_RUN.div_ceil(period);
    (period, step) = (period * times, step * times);
    let (from, to) = (u128::from(from), u128::from(to));
    let reach = 6 * from.max(to);
    // Output `i` is centred on `(2 * i + 1) * from`; the source ends at
    // `2 * from * to`.
    let first = reach.saturating_sub(from).div_ceil(2 * from);
    let end = (2 * from * to + from).saturating_sub(reach) / (2 * from);
    // A window that is padded must lie inside as well: one that starts no later
    // than its length before the source's end.
    let inside = (2 * to * (from - len as u128) + reach + to)
        .saturating_sub(from)
        .div_ceil(2 * from);
    let first = first.min(to) as usize;
    let end = (end.min(inside).min(to) as usize).max(first);
    (period, step, first, end)
}

fn gcd(a: u32, b: u32) -> u32 {
    if b == 0 { a } else { gcd(b, a % b) }
}

/// The length of a window in a table, and the windows it holds when the
/// outputs repeat as [`repeat_of`] says; `exact` when `f64` gives the outputs
/// that repeat the very same weights, so that they need not be compared.
pub(crate) struct Shape {
    pub(crate) len: usize,
    pub(crate) held: usize,
    pub(crate) exact: bool,
    repeat: Repeat,
}

pub(crate) fn shape(from: u32, to: u32, layout: Layout) -> Shape {
    let len = window_len(from, to);
    let fours = len.next_multiple_of(4);
    let len = if layout == Layout::Fours && fours <= from as usize {
        fours
    } else {
        len
    };
    let (period, step, first, end) = repeat_of(from, to, len, layout);
    let repeats = ((end - first) / period).saturating_sub(1);
    // The ratio and every place on the source are then multiples of 1 / 2^17
    // below 2^32, and `f64` rounds none of them.
    let exact = (to / gcd(from, to)).is_power_of_two() && to / gcd(from, to) <= 1 << 16;
    let repeat = if repeats == 0 {
        Repeat::default()
    } else {
        Repeat {
            head: first,
            period,
            step,
            repeats,
        }
    };
    Shape {
        len,
        held: to as usize - repeat.period * repeat.repeats,
        exact,
        repeat,
    }
}

/// The weights of [`fixed_taps_at`] for a pass, in windows no longer than the
/// filter needs, each held once where they repeat. With `whole`, each output's
/// largest weight is stored less one, and its tap's place in the window pushed
/// to `whole` for each window held.
pub(crate) fn shared_taps_at(
    from: u32,
    to: u32,
    layout: Layout,
    bits: i32,
    negate: bool,
    mut whole: Option<&mut Vec<u16>>,
) -> Result<FixedTaps, TooLarge> {
    let Shape {
        len,
        held,
        exact,
        repeat,
    } = shape(from, to, layout);
    let mut weights = Weights::new(from, to, bits, negate);
    let start_of = |i| window(from, to, i).0.min(from as usize - len);
    let mut build = |repeat: Repeat, held: usize| -> Result<Option<FixedTaps>, TooLarge> {
        let mut taps = FixedTaps {
            len,
            starts: Vec::with_capacity(held),
            weights: vec![0; held * len],
            repeat,
        };
        if let Some(whole) = whole.as_deref_mut() {
            whole.clear();
            whole.reserve_exact(held);
        }
        // One window to compare with the one held in its place.
        let mut other = vec![0; if exact || repeat.repeats == 0 { 0 } else { len }];
        for (i, (place, _)) in repeat.places(held).enumerate() {
            if place == taps.starts.len() {
                let start = start_of(i);
                let out = &mut taps.weights[place * len..][..len];
                let largest = weights.make(i, start, whole.is_some(), out)?;
                taps.starts.push(start);
                if let Some(whole) = whole.as_deref_mut() {
                    whole.push(u16::try_from(largest).map_err(|_| TooLarge)?);
                }
            } else if !exact {
                let largest = weights.make(i, start_of(i), whole.is_some(), &mut other)?;
                let same_whole = whole
                    .as_deref()
                    .is_none_or(|whole| usize::from(whole[place]) == largest);
                if other != taps.weights[place * len..][..len] || !same_whole {
                    return Ok(None);
                }
            }
        }
        Ok(Some(taps))
    };
    if let Some(taps) = build(repeat, held)? {
        return Ok(taps);
    }
    // `f64` rounded a weight that repeats to another whole number: a window for
    // each output.
    Ok(build(Repeat::default(), to as usize)?.expect("with no repeats nothing is compared"))
}

/// [`shared_taps_at`] with 14-bit weights.
pub(crate) fn shared_taps(from: u32, to: u32, layout: Layout) -> FixedTaps {
    shared_taps_at(from, to, layout, WEIGHT_BITS, false, None)
        .unwrap_or_else(|TooLarge| unreachable!("14-bit weights fit an i16"))
}

/// Lanczos3 taps from `from` to `to` samples, one window for each output, which
/// the tests hold [`shared_taps`] against: each output's weights
/// rounded to 14 bits and corrected on its largest weight to sum exactly.
///
/// With `pad`, each output's window is widened with zero weights to a
/// multiple of four taps when the source is that wide, moving its start
/// back where the window would run past the source's end, so the across
/// pass can take four pixels per load with no tail.
#[cfg(test)]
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
#[cfg(test)]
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
        repeat: Repeat::default(),
    })
}

/// Taps for an across pass that reads a paired row (see `opaque::Paired`): each
/// window starts on an even pixel and is a multiple of [`PAIRED_STEP`] taps,
/// a zero weight leading a window that would start on an odd one, and each
/// pair of weights is one 32-bit lane, the first in the low half, which a
/// kernel broadcasts to the pair's four channels. Windows that repeat are held
/// once, as in [`FixedTaps`].
// Only the x86-64 kernels read the pairs.
#[cfg_attr(not(target_arch = "x86_64"), allow(dead_code))]
pub(crate) struct PairedTaps {
    pub(crate) len: usize,
    starts: Vec<usize>,
    /// Per window, `len / 2` pairs.
    weights: Vec<i32>,
    repeat: Repeat,
    /// Pixels the paired row must hold: windows may run past the source's
    /// last pixel onto zeros.
    pub(crate) pixels: usize,
}

#[cfg_attr(not(target_arch = "x86_64"), allow(dead_code))]
impl PairedTaps {
    /// The outputs of the axis.
    pub(crate) fn outputs(&self) -> usize {
        self.repeat.outputs(self.starts.len())
    }

    /// Each output's first source pixel and its pairs of weights.
    #[inline]
    pub(crate) fn windows(&self) -> impl Iterator<Item = (usize, &[i32])> {
        Windows::new(&self.starts, &self.weights, self.len / 2, self.repeat)
            .map(|(_, start, weights)| (start, weights))
    }
}

/// Paired windows are a multiple of this many taps.
const PAIRED_STEP: usize = 4;

/// The length of a paired window that holds one of `len` samples from an even
/// sample on.
pub(crate) fn paired_len(len: usize) -> usize {
    (len + 1).next_multiple_of(PAIRED_STEP)
}

/// Two weights as one 32-bit lane, the first in the low half, as
/// `pmaddwd` takes them.
pub(crate) fn weight_pair(first: i16, second: i16) -> i32 {
    i32::from(first as u16) | (i32::from(second) << 16)
}

/// The same 14-bit Lanczos3 weights as [`shared_taps`], laid out for the
/// paired across.
pub(crate) fn paired_taps(from: u32, to: u32) -> PairedTaps {
    let taps = shared_taps(from, to, Layout::Even);
    let len = paired_len(taps.len);
    let mut weights = Vec::with_capacity(taps.starts.len() * len / 2);
    let mut window = vec![0i16; len];
    for (&start, fixed) in taps.starts.iter().zip(taps.weights.chunks_exact(taps.len)) {
        window.fill(0);
        window[start % 2..][..taps.len].copy_from_slice(fixed);
        for pair in window.as_chunks::<2>().0 {
            weights.push(weight_pair(pair[0], pair[1]));
        }
    }
    let mut paired = PairedTaps {
        len,
        starts: taps.starts,
        weights,
        repeat: taps.repeat,
        pixels: from as usize,
    };
    for start in &mut paired.starts {
        *start &= !1;
    }
    // The starts never go back, so the last window ends last.
    let last = paired.windows().last().map_or(0, |(start, _)| start);
    paired.pixels = paired.pixels.max(last + len);
    paired
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Ratios of every kind: whole, of a power of two, of neither, enlarging,
    /// and windows as long as the source.
    fn ratios() -> impl Iterator<Item = (u32, u32)> {
        let small = (1..40).flat_map(|from| (1..60).map(move |to| (from, to)));
        small.chain([
            (2000, 250),
            (2000, 70),
            (3000, 105),
            (3000, 1125),
            (3840, 1280),
            (1920, 1280),
            (1080, 720),
            (2160, 439),
            (1600, 1500),
            (1500, 1600),
            (250, 2000),
            (1999, 250),
            (4096, 3),
            (20480, 5),
        ])
    }

    /// The tables of a resize hold the weights of a window for each output, and
    /// leave out nothing but zeros.
    #[test]
    fn shared_windows_are_the_whole_table() {
        for (from, to) in ratios() {
            let plain = fixed_taps(from, to, false);
            let whole_row = |start: usize, weights: &[i16]| {
                let mut row = vec![0i16; from as usize + 8];
                row[start..][..weights.len()].copy_from_slice(weights);
                row
            };
            for layout in [Layout::Fours, Layout::Even] {
                let shared = shared_taps(from, to, layout);
                assert_eq!(shared.outputs(), to as usize, "{from} to {to}");
                assert_eq!(shared.windows().count(), to as usize);
                for ((start, weights), (at, all)) in shared.windows().zip(plain.windows()) {
                    assert!(start + weights.len() <= from as usize, "{from} to {to}");
                    assert!(
                        whole_row(start, weights) == whole_row(at, all),
                        "{from} to {to}"
                    );
                }
            }
            let paired = paired_taps(from, to);
            assert_eq!(paired.outputs(), to as usize);
            for ((start, pairs), (at, all)) in paired.windows().zip(plain.windows()) {
                let weights: Vec<i16> = pairs
                    .iter()
                    .flat_map(|&pair| [pair as i16, (pair >> 16) as i16])
                    .collect();
                assert!(start.is_multiple_of(2) && start + weights.len() <= paired.pixels);
                let mut row = vec![0i16; paired.pixels.max(from as usize + 8)];
                row[start..][..weights.len()].copy_from_slice(&weights);
                assert!(
                    row[..from as usize + 8] == whole_row(at, all),
                    "{from} to {to}"
                );
            }
        }
    }

    /// The same for the weights of a resize with alpha.
    #[test]
    fn shared_windows_with_a_whole_tap_are_the_whole_table() {
        for (from, to) in ratios() {
            let mut whole = Vec::new();
            let plain = fixed_taps_at(from, to, false, 15, true, Some(&mut whole));
            let mut place = Vec::new();
            let shared = shared_taps_at(from, to, Layout::Fours, 15, true, Some(&mut place));
            let (plain, shared) = match (plain, shared) {
                (Some(plain), Ok(shared)) => (plain, shared),
                // A small weight less one can be too large, and is never used.
                (None, Err(TooLarge)) if from > to * 100 => continue,
                _ => panic!("{from} to {to}"),
            };
            let places = shared.repeat.places(shared.starts.len());
            for (((start, weights), (at, all)), ((held, _), whole)) in
                shared.windows().zip(plain.windows()).zip(places.zip(whole))
            {
                assert_eq!(
                    start + usize::from(place[held]),
                    at + usize::from(whole),
                    "{from} to {to}"
                );
                let all: i64 = (at..).zip(all).map(|(x, &w)| x as i64 * i64::from(w)).sum();
                let ours: i64 = (start..)
                    .zip(weights)
                    .map(|(x, &w)| x as i64 * i64::from(w))
                    .sum();
                assert_eq!(all, ours, "{from} to {to}");
            }
        }
    }

    /// Windows never go back, are no longer than [`window_len`] says, and when
    /// reducing no source sample is in more than six.
    #[test]
    fn a_source_sample_is_in_six_windows_at_most() {
        for (from, to) in ratios().chain([(u32::MAX, u32::MAX - 1), (u32::MAX, 1 << 20)]) {
            let count = to as usize;
            let mut last = (0, 0);
            for i in (0..count.min(3000)).chain(count.saturating_sub(3000).max(3000)..count) {
                let (first, end) = window(from, to, i);
                assert!(first < end && end <= from as usize, "{from} to {to}");
                assert!(end - first <= window_len(from, to), "{from} to {to}");
                assert!(first >= last.0 && end >= last.1, "{from} to {to}");
                if from >= to && i + 6 < count {
                    assert!(window(from, to, i + 6).0 >= end, "{from} to {to}");
                }
                last = (first, end);
            }
        }
    }
}
