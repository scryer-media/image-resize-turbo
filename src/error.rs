//! Why a resize was refused or stopped.

use std::fmt;

/// An error of a [`RowSink`](crate::RowSink), of any type.
pub type SinkError = Box<dyn std::error::Error + Send + Sync + 'static>;

/// Why a resize was refused or stopped.
#[non_exhaustive]
#[derive(Debug)]
pub enum ResizeError {
    /// The source has a side of zero pixels.
    SourceEmpty,
    /// A size to resize to has a side of zero pixels.
    TargetEmpty,
    /// A side would become more than 4,096 times smaller, for which the
    /// weights are not exact enough.
    ReductionTooLarge {
        /// The side of the source.
        from: u32,
        /// The side it was to become.
        to: u32,
    },
    /// The resize may hold more than [`ResizeOptions::max_memory`] allows.
    ///
    /// [`ResizeOptions::max_memory`]: crate::ResizeOptions::max_memory
    MemoryLimit {
        /// The most bytes the resize may hold.
        required: u64,
        /// The bytes it is allowed.
        limit: usize,
    },
    /// This CPU cannot run the kernel that was asked for.
    KernelUnavailable(crate::Kernel),
    /// The bytes of a picture do not fit its width, height and stride.
    BufferLength {
        /// The bytes such a picture has: at the least, when the stride was
        /// given, and exactly otherwise.
        expected: usize,
        /// The bytes that were given.
        actual: usize,
    },
    /// The rows of a picture are longer than its stride.
    StrideTooSmall {
        /// The bytes of a row.
        row: usize,
        /// The bytes from one row to the next.
        stride: usize,
    },
    /// The sides of a picture are too large for this machine to address.
    TooLarge,
    /// A pushed row is not as long as a row of the source.
    RowLength {
        /// The bytes of a row of the source.
        expected: usize,
        /// The bytes that were pushed.
        actual: usize,
    },
    /// The resize was given fewer rows than the source has, or more.
    RowCount {
        /// The rows of the source.
        expected: u32,
        /// The rows that were pushed, with the one too many.
        pushed: u32,
    },
    /// A [`RowSink`](crate::RowSink) refused a row, with this error.
    Sink(SinkError),
    /// A [`RowSink`](crate::RowSink) refused a row before, and the resize
    /// cannot go on.
    Stopped,
}

impl fmt::Display for ResizeError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::SourceEmpty => f.write_str("the source has a side of zero pixels"),
            Self::TargetEmpty => f.write_str("a size to resize to has a side of zero pixels"),
            Self::ReductionTooLarge { from, to } => {
                write!(
                    f,
                    "{from} pixels to {to} is more than {} to one",
                    crate::taps::MAX_REDUCTION
                )
            }
            Self::MemoryLimit { required, limit } => write!(
                f,
                "the resize may hold {required} bytes, and is allowed {limit}"
            ),
            Self::KernelUnavailable(kernel) => {
                write!(f, "this CPU cannot run the {} kernel", kernel.name())
            }
            Self::BufferLength { expected, actual } => {
                write!(
                    f,
                    "the picture has {expected} bytes, and {actual} were given"
                )
            }
            Self::StrideTooSmall { row, stride } => {
                write!(
                    f,
                    "a row of {row} bytes is longer than the stride of {stride}"
                )
            }
            Self::TooLarge => f.write_str("the picture is too large to address"),
            Self::RowLength { expected, actual } => {
                write!(f, "a row of the source has {expected} bytes, not {actual}")
            }
            Self::RowCount { expected, pushed } => {
                write!(f, "the source has {expected} rows, not {pushed}")
            }
            Self::Sink(_) => f.write_str("a row sink refused a row"),
            Self::Stopped => f.write_str("the resize stopped when a row sink refused a row"),
        }
    }
}

impl std::error::Error for ResizeError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::Sink(error) => Some(&**error),
            _ => None,
        }
    }
}
