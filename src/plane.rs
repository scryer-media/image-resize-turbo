//! The opaque resize of a single plane: the taps, the ring and the down pass
//! of [`OpaqueResize`](crate::OpaqueResize), with one byte a pixel. A plane
//! comes out as any channel of an RGB picture made of three copies of it.

use crate::{
    ResizeError, ResizeOptions,
    down::Down,
    memory::{self, Kind},
    opaque::{Passes, bytes_to_ring, finish_row},
    taps::{FixedTaps, Layout, WEIGHT_BITS, shared_taps},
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
    to: (u32, u32),
    passes: Passes,
    /// None when the width stays.
    across: Option<FixedTaps>,
    /// None when the size stays, and the rows are handed over as they are.
    down: Option<Down>,
    pushed: usize,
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
        // What the weights are made from is gone before the rows are there.
        let across = (from.0 != to.0).then(|| shared_taps(from.0, to.0, Layout::Fours));
        let down =
            (from != to).then(|| Down::new((from.1, to.1), to.0 as usize, WEIGHT_BITS, false));
        Ok(Self {
            from: (from.0 as usize, from.1 as usize),
            to,
            passes: options.kernel().passes(),
            across,
            out: vec![0; if down.is_some() { to.0 as usize } else { 0 }],
            down,
            pushed: 0,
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
        if self.pushed == self.from.1 {
            return Err(ResizeError::RowCount {
                expected: self.from.1 as u32,
                pushed: (self.pushed as u32).saturating_add(1),
            });
        }
        self.pushed += 1;
        let Some(down) = &mut self.down else {
            put(source);
            return Ok(());
        };
        let filtered = down.slot();
        match &self.across {
            Some(taps) => (self.passes.plane)(taps, source, filtered),
            None => bytes_to_ring::<1, 1>(source, filtered),
        }
        down.push(self.passes.accumulate, |_, finished| {
            finish_row(&self.passes, finished, &mut self.out);
            put(&self.out);
            Ok(())
        })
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
            .field("to", &self.to)
            .field("pushed", &self.pushed)
            .finish_non_exhaustive()
    }
}
