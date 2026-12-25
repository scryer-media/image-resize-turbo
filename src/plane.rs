//! The opaque resize of a single plane: the taps, the ring and the down pass
//! of [`OpaqueResize`](crate::OpaqueResize), with one byte a pixel. A plane
//! comes out as any channel of an RGB picture made of three copies of it.

use crate::{
    ResizeError, ResizeOptions,
    memory::{self, Kind},
    opaque::{RING_BIAS, RING_BITS, narrow_ring, ring_to_byte},
    taps::{FixedTaps, fixed_taps},
};

/// A resize of a single plane of one byte a pixel, fed a row at a time: a grey
/// picture, or one channel of a picture.
///
/// The plane comes out as it would as a channel of an opaque picture. No source
/// row is kept after [`push`](Self::push) returns, and no finished one after it
/// has been handed over.
///
/// ```
/// use image_resize_turbo::{PlaneResize, ResizeOptions};
///
/// let mut small = Vec::new();
/// let mut resize = PlaneResize::new((64, 48), (32, 24), &ResizeOptions::new())?;
/// for _ in 0..48 {
///     resize.push(&[90; 64], |row| small.extend_from_slice(row))?;
/// }
/// resize.finish()?;
/// assert_eq!(small, [90; 32 * 24]);
/// # Ok::<(), image_resize_turbo::ResizeError>(())
/// ```
#[must_use]
pub struct PlaneResize {
    from: (usize, usize),
    width: usize,
    height: usize,
    across: Option<FixedTaps>,
    down: Option<FixedTaps>,
    down_pass: fn(&[i16], &[usize], &[i16], &mut [u8]),
    ring: Vec<i16>,
    ring_rows: usize,
    rows: Vec<usize>,
    pushed: usize,
    next: usize,
    out: Vec<u8>,
}

impl PlaneResize {
    /// A resize of a plane of `from` pixels to `to`, each a width and a height.
    ///
    /// # Errors
    ///
    /// When a side is zero, `to` is too small for the source, or the resize
    /// would hold more than [`ResizeOptions::max_memory`]. Nothing is
    /// allocated before that is known.
    pub fn new(
        from: (u32, u32),
        to: (u32, u32),
        options: &ResizeOptions,
    ) -> Result<Self, ResizeError> {
        Self::with_kind(Kind::PlaneRows, from, to, options)
    }

    /// [`new`](Self::new) for a caller that keeps all of the result.
    pub(crate) fn whole(
        from: (u32, u32),
        to: (u32, u32),
        options: &ResizeOptions,
    ) -> Result<Self, ResizeError> {
        Self::with_kind(Kind::Plane, from, to, options)
    }

    fn with_kind(
        kind: Kind,
        from: (u32, u32),
        to: (u32, u32),
        options: &ResizeOptions,
    ) -> Result<Self, ResizeError> {
        memory::check(kind, from, std::iter::once(to), options)?;
        let across = (from.0 != to.0).then(|| fixed_taps(from.0, to.0, true));
        let down = (from.1 != to.1).then(|| fixed_taps(from.1, to.1, false));
        let ring_rows = down.as_ref().map_or(1, |taps| taps.len);
        let width = to.0 as usize;
        Ok(Self {
            from: (from.0 as usize, from.1 as usize),
            width,
            height: to.1 as usize,
            across,
            down,
            down_pass: options.kernel().passes().down,
            ring: vec![0; ring_rows * width],
            ring_rows,
            rows: Vec::with_capacity(ring_rows),
            pushed: 0,
            next: 0,
            out: vec![0; width],
        })
    }

    /// Takes the next source row, top first: one byte for each pixel. `put` is
    /// given every row of the result that it completes, in order.
    ///
    /// # Errors
    ///
    /// When the row has another length, or the source has no more rows. The
    /// resize is then as it was.
    pub fn push(&mut self, source: &[u8], mut put: impl FnMut(&[u8])) -> Result<(), ResizeError> {
        if source.len() != self.from.0 {
            return Err(ResizeError::RowLength {
                expected: self.from.0,
                actual: source.len(),
            });
        }
        let y = self.pushed;
        if y == self.from.1 {
            return Err(ResizeError::RowCount {
                expected: self.from.1 as u32,
                pushed: (y as u32).saturating_add(1),
            });
        }
        self.pushed += 1;
        let filtered = &mut self.ring[(y % self.ring_rows) * self.width..][..self.width];
        match &self.across {
            Some(taps) => {
                for ((out, &start), weights) in filtered
                    .iter_mut()
                    .zip(&taps.starts)
                    .zip(taps.weights.chunks_exact(taps.len))
                {
                    let sum = source[start..][..taps.len]
                        .iter()
                        .zip(weights)
                        .map(|(&byte, &weight)| i32::from(byte) * i32::from(weight))
                        .sum();
                    *out = narrow_ring(sum);
                }
            }
            None => {
                for (out, &byte) in filtered.iter_mut().zip(source) {
                    *out = ((i32::from(byte) << RING_BITS) - RING_BIAS) as i16;
                }
            }
        }
        let Some(taps) = &self.down else {
            for (out, &sample) in self.out.iter_mut().zip(&*filtered) {
                *out = ring_to_byte(sample);
            }
            put(&self.out);
            self.next += 1;
            return Ok(());
        };
        while self.next < self.height {
            let start = taps.starts[self.next];
            if start + taps.len > self.pushed {
                break;
            }
            self.rows.clear();
            self.rows
                .extend((start..start + taps.len).map(|y| (y % self.ring_rows) * self.width));
            let weights = &taps.weights[self.next * taps.len..][..taps.len];
            (self.down_pass)(&self.ring, &self.rows, weights, &mut self.out);
            put(&self.out);
            self.next += 1;
        }
        Ok(())
    }

    /// Checks that the resize is complete.
    ///
    /// # Errors
    ///
    /// When source rows are missing.
    pub fn finish(self) -> Result<(), ResizeError> {
        if self.pushed == self.from.1 {
            Ok(())
        } else {
            Err(ResizeError::RowCount {
                expected: self.from.1 as u32,
                pushed: self.pushed as u32,
            })
        }
    }
}

impl std::fmt::Debug for PlaneResize {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("PlaneResize")
            .field("from", &self.from)
            .field("to", &(self.width, self.height))
            .field("pushed", &self.pushed)
            .finish_non_exhaustive()
    }
}
