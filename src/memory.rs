//! The checks a resize passes before anything is allocated for it.

use crate::{
    ResizeError, ResizeOptions,
    taps::{MAX_REDUCTION, tap_len},
};

/// What a resize makes, and so what it holds.
#[derive(Clone, Copy)]
pub(crate) enum Kind {
    /// Pictures, of an opaque source.
    Opaque,
    /// Rows, of an opaque source.
    OpaqueRows,
    /// Pictures, of a source with alpha.
    Alpha,
    /// A whole plane.
    Plane,
    /// Rows of a plane.
    PlaneRows,
}

impl Kind {
    /// The most bytes of a filtered row for each output pixel.
    fn ring(self) -> u128 {
        match self {
            // Four samples of two bytes.
            Self::Opaque | Self::OpaqueRows => 8,
            // Two halves of each.
            Self::Alpha => 16,
            Self::Plane | Self::PlaneRows => 2,
        }
    }

    /// Bytes of each pixel of the result that are kept.
    fn output(self) -> u128 {
        match self {
            Self::Opaque | Self::Alpha => 4,
            Self::Plane => 1,
            Self::OpaqueRows | Self::PlaneRows => 0,
        }
    }
}

/// The most bytes that the weights of one axis take, with what is held while
/// they are made; nothing for an axis left at its size.
fn axis(from: u32, to: u32) -> u128 {
    if from == to {
        return 0;
    }
    // A window is padded to a multiple of four samples, and one that has to
    // start on an even sample can take another four.
    let len = tap_len(from, to) as u128 + 4;
    // For each output: its weights once as `i16` and once as pairs of them,
    // its start in both, and the place of a whole weight. While they are made,
    // one window as `f64`, as `i32` and as `i16`.
    u128::from(to) * (len * 4 + 18) + len * 14
}

/// The most bytes a resize to one size holds.
fn target(kind: Kind, source: (u32, u32), (width, height): (u32, u32)) -> u128 {
    let ring_rows = if source.1 == height {
        1
    } else {
        tap_len(source.1, height) as u128
    };
    let (columns, rows) = (u128::from(width), u128::from(height));
    axis(source.0, width)
        + axis(source.1, height)
        // The filtered rows and the offset of each.
        + ring_rows * (columns * kind.ring() + 8)
        // One row of the result before its last step: four `i32` a pixel.
        + columns * 16
        + columns * rows * kind.output()
}

/// Refuses a resize that cannot be done, or that may hold more than the options
/// allow. With `Ok`, every buffer of the resize has a size that fits an
/// `isize`.
pub(crate) fn check(
    kind: Kind,
    source: (u32, u32),
    sizes: impl Iterator<Item = (u32, u32)>,
    options: &ResizeOptions,
) -> Result<(), ResizeError> {
    if !options.kernel().is_available() {
        return Err(ResizeError::KernelUnavailable(options.kernel()));
    }
    if source.0 == 0 || source.1 == 0 {
        return Err(ResizeError::SourceEmpty);
    }
    // The current row as pairs or premultiplied: four `i16` a pixel, and up to
    // four pixels more.
    let mut required = (u128::from(source.0) + 4) * 8;
    for size in sizes {
        if size.0 == 0 || size.1 == 0 {
            return Err(ResizeError::TargetEmpty);
        }
        for (from, to) in [(source.0, size.0), (source.1, size.1)] {
            if from.div_ceil(MAX_REDUCTION) > to {
                return Err(ResizeError::ReductionTooLarge { from, to });
            }
        }
        required += target(kind, source, size) + size_of::<TargetSize>() as u128;
    }
    let limit = options.max_memory();
    if required > limit.min(isize::MAX as usize) as u128 {
        return Err(ResizeError::MemoryLimit {
            required: u64::try_from(required).unwrap_or(u64::MAX),
            limit,
        });
    }
    Ok(())
}

/// More than what is kept of a size apart from its buffers.
type TargetSize = [u64; 64];

#[cfg(test)]
mod tests {
    use super::*;

    fn refuse(source: (u32, u32), size: (u32, u32)) -> ResizeError {
        for kind in [Kind::Opaque, Kind::OpaqueRows, Kind::Alpha, Kind::PlaneRows] {
            check(kind, source, [size].into_iter(), &ResizeOptions::new()).unwrap_err();
        }
        check(
            Kind::Opaque,
            source,
            [size].into_iter(),
            &ResizeOptions::new(),
        )
        .unwrap_err()
    }

    #[test]
    fn the_largest_sides_overflow_nothing() {
        const MAX: u32 = u32::MAX;
        for (source, size) in [
            ((1, 1), (MAX, MAX)),
            ((1, 1), (MAX, 1)),
            ((1, 1), (1, MAX)),
            ((MAX, MAX), (MAX, MAX)),
            ((MAX, MAX), (MAX - 1, MAX - 1)),
            ((MAX, 1), (MAX, 1)),
        ] {
            assert!(
                matches!(refuse(source, size), ResizeError::MemoryLimit { .. }),
                "{source:?} to {size:?}"
            );
        }
        let options = ResizeOptions::new().with_max_memory(usize::MAX);
        let result = check(Kind::Alpha, (1, 1), [(MAX, MAX); 3].into_iter(), &options);
        assert!(matches!(result, Err(ResizeError::MemoryLimit { .. })));
    }

    #[test]
    fn a_side_is_reduced_no_more_than_the_weights_allow() {
        let options = ResizeOptions::new();
        let one = |source, size| check(Kind::Opaque, source, [size].into_iter(), &options);
        assert!(one((4096, 8192), (1, 2)).is_ok());
        for (source, size, from, to) in [
            ((4097, 1), (1, 1), 4097, 1),
            ((9, 8193), (9, 2), 8193, 2),
            ((u32::MAX, 1), (1, 1), u32::MAX, 1),
        ] {
            match one(source, size) {
                Err(ResizeError::ReductionTooLarge { from: f, to: t }) => {
                    assert_eq!((f, t), (from, to));
                }
                other => panic!("{source:?} to {size:?}: {other:?}"),
            }
        }
    }

    /// Pictures of a hundred million pixels, and sides of 65,535.
    #[test]
    fn large_pictures_fit_the_default() {
        for (source, size) in [
            ((10_000, 10_000), (9_999, 9_999)),
            ((16_384, 6_103), (16_000, 5_960)),
            ((65_535, 1_500), (16_384, 375)),
            ((1_500, 65_535), (375, 16_384)),
        ] {
            for kind in [Kind::Opaque, Kind::OpaqueRows, Kind::Alpha, Kind::PlaneRows] {
                check(kind, source, [size].into_iter(), &ResizeOptions::new()).unwrap();
            }
        }
    }
}
