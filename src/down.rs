//! The down stage every resize shares: which output rows a source row
//! completes, and what is held until then.
//!
//! A filter that covers a few source rows keeps them, filtered across, in a
//! ring, and an output row is summed from it once its last source row is there.
//! One that covers many would keep them all. As no source row is in the windows
//! of more than six output rows when the height is reduced, the sums of those
//! six are kept instead, and each source row is added to them and dropped. Both
//! add the same whole numbers, so both give the same bytes.

use crate::{
    ResizeError,
    taps::{TooLarge, Weights, tap_len, window, window_len},
};

/// The most output rows whose windows share a source row, when reducing.
pub(crate) const LIVE: usize = 6;
/// The most source rows added to the sums at once, so that each sum is loaded
/// and stored once for several of them.
pub(crate) const BATCH: usize = 4;

/// Adds filtered rows to a row of sums: the rows, one after the other, each as
/// long as the sums, and a weight for each of them.
pub(crate) type Accumulate = fn(&[i16], &[i16], &mut [i32]);

pub(crate) fn accumulate_scalar(rows: &[i16], weights: &[i16], sums: &mut [i32]) {
    accumulate_from(rows, weights, sums, 0);
}

/// [`accumulate_scalar`] from column `x` on, for a kernel's last columns.
pub(crate) fn accumulate_from(rows: &[i16], weights: &[i16], sums: &mut [i32], x: usize) {
    for (row, &weight) in rows.chunks_exact(sums.len()).zip(weights) {
        for (sum, &sample) in sums[x..].iter_mut().zip(&row[x..]) {
            *sum = sum.wrapping_add(i32::from(sample) * i32::from(weight));
        }
    }
}

/// How many rows a down stage holds, and of what.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(crate) enum Plan {
    /// The height stays: the row that was filtered last.
    One,
    /// As many filtered rows as a window is high.
    Ring(usize),
    /// [`LIVE`] rows of sums, and as many filtered rows as are added at once.
    Sums(usize),
}

impl Plan {
    /// For rows of `row` samples.
    pub(crate) fn new(from: u32, to: u32, row: usize) -> Self {
        if from == to {
            return Self::One;
        }
        // An output row is completed every `from / to` source rows, and the rows
        // so far are then added, so no more than that are ever waiting.
        let sums = Self::Sums((from.div_ceil(to) as usize).min(BATCH));
        let ring = Self::Ring(window_len(from, to));
        // Fewer source rows overlap only when the height is reduced.
        if from > to && sums.bytes(from, to, row) < ring.bytes(from, to, row) {
            sums
        } else {
            ring
        }
    }

    /// Windows of weights held at a time.
    fn tables(self, to: u32) -> usize {
        match self {
            Self::One => 0,
            // All of a few are made at first, and what they are made from is
            // gone before there are any rows.
            _ if to as usize <= LIVE => to as usize,
            Self::Ring(_) => 1,
            Self::Sums(_) => LIVE,
        }
    }

    /// The most bytes held for rows of `row` samples.
    pub(crate) fn bytes(self, from: u32, to: u32, row: usize) -> u128 {
        let tables = self.tables(to) as u128 * window_len(from, to) as u128 * 2;
        let making = tap_len(from, to) as u128 * 8;
        let row = row as u128;
        let rows = match self {
            Self::One => return row * 2,
            Self::Ring(rows) => rows as u128 * (row * 2 + 8),
            Self::Sums(batch) => (LIVE * 4 + batch * 2) as u128 * row,
        };
        if to as usize <= LIVE {
            tables + making.max(rows)
        } else {
            tables + making + rows
        }
    }
}

/// A finished output row, before its last step.
pub(crate) enum Finished<'a> {
    /// The filtered row itself.
    Row(&'a [i16]),
    /// To be summed: the ring, where each of the window's rows starts in it,
    /// their weights, and the start of one to add once more whole.
    Window {
        ring: &'a [i16],
        rows: &'a [usize],
        weights: &'a [i16],
        whole: Option<usize>,
    },
    /// The sums. They are not needed after this.
    Sums(&'a mut [i32]),
}

/// The down stage of a resize to one size.
pub(crate) struct Down {
    plan: Plan,
    from: u32,
    to: u32,
    /// Samples in a row.
    row: usize,
    /// The source rows so far, and the output rows that are finished.
    pushed: usize,
    next: usize,
    /// The window of output row `next`.
    window: (usize, usize),
    /// None when the height stays, or when all weights are made.
    weights: Option<Weights>,
    /// Weights of an output row's window: of one, or of each of [`LIVE`] or
    /// fewer, by output row modulo that.
    tables: Vec<i16>,
    /// The row of each of those windows that counts once more whole, if a weight
    /// is too large without.
    whole: [Option<u16>; LIVE],
    /// The filtered rows, by source row modulo as many as there are, or those
    /// not yet added to the sums.
    ring: Vec<i16>,
    /// Where the rows of a window start in the ring, reused.
    rows: Vec<usize>,
    /// Rows of sums, by output row modulo [`LIVE`].
    sums: Vec<i32>,
    /// How many of them are in use, and the first source row of each.
    live: usize,
    starts: [u32; LIVE],
    /// Filtered rows that wait to be added.
    waiting: usize,
}

impl Down {
    /// From `from` rows to `to`, of `row` samples each, with weights of `bits`
    /// fractional bits, negated when `negate`.
    pub(crate) fn new((from, to): (u32, u32), row: usize, bits: i32, negate: bool) -> Self {
        let plan = Plan::new(from, to, row);
        let (ring, rows, sums) = match plan {
            Plan::One => (1, 0, 0),
            Plan::Ring(rows) => (rows, rows, 0),
            Plan::Sums(batch) => (batch, 0, LIVE),
        };
        let mut down = Self {
            plan,
            from,
            to,
            row,
            pushed: 0,
            next: 0,
            window: window(from, to, 0),
            weights: (from != to).then(|| Weights::new(from, to, bits, negate)),
            tables: vec![0; plan.tables(to) * window_len(from, to)],
            whole: [None; LIVE],
            ring: Vec::new(),
            rows: Vec::new(),
            sums: Vec::new(),
            live: 0,
            starts: [0; LIVE],
            waiting: 0,
        };
        if to as usize <= LIVE {
            for i in 0..to as usize {
                down.make_weights(i, i);
            }
            down.weights = None;
        }
        down.ring = vec![0; ring * row];
        down.rows = Vec::with_capacity(rows);
        down.sums = vec![0; sums * row];
        down
    }

    /// Whether finished rows come as [`Finished::Sums`].
    pub(crate) fn keeps_sums(&self) -> bool {
        matches!(self.plan, Plan::Sums(_))
    }

    /// Where the next source row goes, filtered across.
    pub(crate) fn slot(&mut self) -> &mut [i16] {
        let place = match self.plan {
            Plan::One => 0,
            Plan::Ring(rows) => self.pushed % rows,
            Plan::Sums(_) => self.waiting,
        };
        &mut self.ring[place * self.row..][..self.row]
    }

    /// Takes the row that [`slot`](Self::slot) was filled with, and hands each
    /// output row it completes to `put` with its number.
    pub(crate) fn push(
        &mut self,
        accumulate: Accumulate,
        mut put: impl FnMut(usize, Finished<'_>) -> Result<(), ResizeError>,
    ) -> Result<(), ResizeError> {
        self.pushed += 1;
        match self.plan {
            Plan::One => {
                put(self.next, Finished::Row(&self.ring))?;
                self.next += 1;
            }
            Plan::Ring(count) => {
                while self.is_complete() {
                    let (first, end) = self.window;
                    let place = if self.to as usize <= LIVE {
                        self.next
                    } else {
                        0
                    };
                    self.make_weights(self.next, place);
                    self.rows.clear();
                    self.rows
                        .extend((first..end).map(|y| (y % count) * self.row));
                    put(
                        self.next,
                        Finished::Window {
                            ring: &self.ring,
                            rows: &self.rows,
                            weights: &self.tables[place * window_len(self.from, self.to)..]
                                [..end - first],
                            whole: self.whole[place].map(|row| self.rows[usize::from(row)]),
                        },
                    )?;
                    self.advance();
                }
            }
            Plan::Sums(batch) => {
                self.waiting += 1;
                if self.waiting == batch || self.is_complete() {
                    self.add_waiting(accumulate);
                }
                while self.is_complete() {
                    let sums = &mut self.sums[self.next % LIVE * self.row..][..self.row];
                    put(self.next, Finished::Sums(sums))?;
                    self.live -= 1;
                    self.advance();
                }
            }
        }
        Ok(())
    }

    /// Whether every source row of output row `next` has come.
    fn is_complete(&self) -> bool {
        self.next < self.to as usize && self.pushed >= self.window.1
    }

    fn advance(&mut self) {
        self.next += 1;
        if self.next < self.to as usize {
            self.window = window(self.from, self.to, self.next);
        }
    }

    /// Makes the weights of output row `i` as table `place`, unless all are made.
    fn make_weights(&mut self, i: usize, place: usize) {
        let Some(weights) = &mut self.weights else {
            return;
        };
        let len = window_len(self.from, self.to);
        let (first, end) = window(self.from, self.to, i);
        // Windows that do not reach an edge all have the same weights when the
        // height is reduced by a whole number: `f64` rounds none of what they
        // are made from, and none is above one.
        if self.from.is_multiple_of(self.to) && i > 0 {
            let inside = |(first, end)| first > 0 && end < self.from as usize;
            if inside((first, end)) && inside(window(self.from, self.to, i - 1)) {
                let before = (i - 1) % LIVE * len;
                // One table, of a ring, is as it was left for the row before.
                if self.tables.len() > len {
                    self.tables.copy_within(before..before + len, place * len);
                }
                return;
            }
        }
        let out = &mut self.tables[place * len..][..end - first];
        self.whole[place] = match weights.make(i, first, false, out) {
            Ok(_) => None,
            // Only a window of a few samples has a weight above one, and its
            // largest is about 1.28, within `MAX_REDUCTION`.
            Err(TooLarge) => {
                let row = weights.make(i, first, true, out).ok();
                row.and_then(|row| u16::try_from(row).ok())
            }
        };
    }

    /// Adds the rows that wait to the sums of each output row they are in.
    fn add_waiting(&mut self, accumulate: Accumulate) {
        let len = window_len(self.from, self.to);
        while self.live < LIVE && self.next + self.live < self.to as usize {
            let i = self.next + self.live;
            let (first, _) = window(self.from, self.to, i);
            if first >= self.pushed {
                break;
            }
            let place = i % LIVE;
            self.starts[place] = first as u32;
            self.make_weights(i, place);
            debug_assert!(self.whole[place].is_none(), "a weight above one");
            self.sums[place * self.row..][..self.row].fill(0);
            self.live += 1;
        }
        let base = self.pushed - self.waiting;
        for i in self.next..self.next + self.live {
            let place = i % LIVE;
            let first = self.starts[place] as usize;
            // The first rows that wait can be before the output's window, but its
            // last is never before the last of them.
            let skipped = first.saturating_sub(base);
            let weights = &self.tables[place * len..][base + skipped - first..self.pushed - first];
            accumulate(
                &self.ring[skipped * self.row..self.waiting * self.row],
                weights,
                &mut self.sums[place * self.row..][..self.row],
            );
        }
        self.waiting = 0;
    }
}

#[cfg(target_arch = "aarch64")]
pub(crate) mod neon;
#[cfg(target_arch = "x86_64")]
pub(crate) mod x86;

#[cfg(test)]
mod tests;
