//! The checks a resize passes before anything is allocated for it.

use crate::{
    ResizeError, ResizeOptions,
    down::Plan,
    taps::{Layout, MAX_REDUCTION, paired_len, shape, tap_len},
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
    /// Samples of a filtered row for each output pixel.
    fn samples(self) -> u128 {
        match self {
            Self::Opaque | Self::OpaqueRows => 3,
            // Two halves of each of four.
            Self::Alpha => 8,
            Self::Plane | Self::PlaneRows => 1,
        }
    }

    /// Bytes of each pixel of the row of the result that is being made.
    fn row(self) -> u128 {
        match self {
            Self::Opaque | Self::OpaqueRows => 3,
            // Four sums.
            Self::Alpha => 16,
            Self::Plane | Self::PlaneRows => 1,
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

/// The most bytes that the weights of the across pass take, with what is held
/// while they are made; nothing for a width left as it is. With `pairs` they are
/// laid out for a paired row.
fn across(from: u32, to: u32, pairs: bool) -> u128 {
    if from == to {
        return 0;
    }
    let layout = if pairs { Layout::Even } else { Layout::Fours };
    let shape = shape(from, to, layout);
    // Windows that `f64` may not repeat exactly can take one for each output.
    let held = if shape.exact { shape.held } else { to as usize };
    // For each window: its weights as `i16`, its start and the place of a whole
    // weight, and then its weights as pairs. While they are made, one window as
    // `f64` and one to compare with or to pair.
    let paired = if pairs { paired_len(shape.len) } else { 0 };
    held as u128 * ((shape.len + paired) as u128 * 2 + 10)
        + tap_len(from, to) as u128 * 8
        + shape.len.max(paired) as u128 * 2
}

/// The most bytes a resize to one size holds.
fn target(kind: Kind, source: (u32, u32), size: (u32, u32), pairs: bool) -> u128 {
    let (columns, rows) = (u128::from(size.0), u128::from(size.1));
    let kept = columns * rows * kind.output();
    if source == size && !matches!(kind, Kind::Alpha) {
        // Rows are handed on as they come, at most without their alpha.
        return columns * kind.row() + kept;
    }
    let row = size.0 as usize * kind.samples() as usize;
    across(source.0, size.0, pairs)
        + Plan::new(source.1, size.1, row).bytes(source.1, size.1, row)
        + columns * kind.row()
        + kept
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
    let pairs = match kind {
        Kind::Opaque | Kind::OpaqueRows => options.kernel().passes().reads_pairs(),
        Kind::Alpha | Kind::Plane | Kind::PlaneRows => false,
    };
    // The current row as pairs or premultiplied: four `i16` a pixel, and for
    // pairs up to four pixels more.
    let mut required = if pairs || matches!(kind, Kind::Alpha) {
        (u128::from(source.0) + 4) * 8
    } else {
        0
    };
    for size in sizes {
        if size.0 == 0 || size.1 == 0 {
            return Err(ResizeError::TargetEmpty);
        }
        for (from, to) in [(source.0, size.0), (source.1, size.1)] {
            if from.div_ceil(MAX_REDUCTION) > to {
                return Err(ResizeError::ReductionTooLarge { from, to });
            }
        }
        required += target(kind, source, size, pairs) + size_of::<TargetSize>() as u128;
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
type TargetSize = [u64; 80];
const _: () = {
    // With the sink that the caller's list of sizes has beside each.
    let most = size_of::<TargetSize>() - 64;
    assert!(size_of::<crate::opaque::Target<'_>>() <= most);
    assert!(size_of::<crate::alpha::Target>() <= most);
};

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
            ((MAX, MAX), (MAX, MAX)),
            ((MAX, MAX), (MAX - 1, MAX - 1)),
            ((MAX, 1), (MAX, 1)),
        ] {
            assert!(
                matches!(refuse(source, size), ResizeError::MemoryLimit { .. }),
                "{source:?} to {size:?}"
            );
        }
        // Rows that are handed over one at a time need no memory for a height.
        for (kind, fits) in [
            (Kind::Opaque, false),
            (Kind::OpaqueRows, true),
            (Kind::Alpha, false),
            (Kind::Plane, false),
            (Kind::PlaneRows, true),
        ] {
            let sizes = [(1, MAX)].into_iter();
            let result = check(kind, (1, 1), sizes, &ResizeOptions::new());
            assert_eq!(result.is_ok(), fits);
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
