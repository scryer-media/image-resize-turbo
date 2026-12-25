//! Lanczos image resizing, whole or a few rows at a time.
//!
//! ```
//! use image_resize_turbo::{ImageView, PixelLayout, ResizeOptions, resize};
//!
//! // Red, green, blue and alpha for each pixel, row by row.
//! let pixels = [200, 100, 50, 255].repeat(640 * 480);
//! let picture = ImageView::new(PixelLayout::Rgba, &pixels, 640, 480)?;
//! let small = resize(picture, (320, 240), &ResizeOptions::new())?;
//! assert_eq!((small.width(), small.height()), (320, 240));
//! assert_eq!(small.as_bytes()[..4], [200, 100, 50, 255]);
//! # Ok::<(), image_resize_turbo::ResizeError>(())
//! ```
//!
//! The filter is Lanczos with three lobes, applied to the stored sRGB values,
//! 8 bits each. The arithmetic is in fixed point: a flat picture stays flat, and
//! the result is the same on every processor.
//!
//! # A picture in memory
//!
//! - [`resize`] takes an [`ImageView`], RGB or RGBA and with any distance
//!   between its rows, and gives an [`RgbaImage`].
//! - [`resize_many`] makes several sizes in one pass over the picture.
//! - [`resize_plane`] takes a single plane, such as a grey picture.
//!
//! # A picture that comes in rows
//!
//! These take one source row at a time and keep no more of the source than the
//! filter needs, so a decoder can push its rows as it makes them.
//!
//! - [`OpaqueResize`] takes rows of RGB or RGBA whose alpha does not matter. It
//!   gives a picture for each size, or hands the finished rows to a [`RowSink`],
//!   so that the result is not held either.
//! - [`TranslucentResize`] takes rows of RGBA with alpha.
//! - [`PlaneResize`] takes rows of a single plane, and hands out finished ones.
//!
//! # Limits
//!
//! A size that is wrong gives a [`ResizeError`]. The memory a resize may hold
//! is worked out first, and one that may take more than
//! [`ResizeOptions::max_memory`] is refused before anything is allocated. No
//! side can become more than 4,096 times smaller.
//!
//! # Processors
//!
//! The portable code is complete on its own. On x86-64 there are also kernels
//! for SSE2, SSSE3, AVX2, AVX-VNNI and AVX-512, and on AArch64 for NEON. The
//! best one is chosen when the program runs, and every [`Kernel`] gives the same
//! bytes.

#![warn(missing_docs)]
#![deny(unsafe_op_in_unsafe_fn)]

mod alpha;
mod down;
mod error;
mod kernel;
mod memory;
mod opaque;
mod options;
mod picture;
mod plane;
mod taps;
mod whole;

#[cfg(test)]
mod kernel_tests;
#[cfg(test)]
mod reference;
#[cfg(test)]
mod reference_tests;

pub use alpha::TranslucentResize;
pub use error::{ResizeError, SinkError};
pub use kernel::Kernel;
pub use opaque::{OpaqueResize, RowSink};
pub use options::ResizeOptions;
pub use picture::{ImageView, PixelLayout, RgbaImage};
pub use plane::PlaneResize;
pub use whole::{resize, resize_many, resize_plane};

/// The examples in the README, compiled as doctests.
#[cfg(doctest)]
#[doc = include_str!("../README.md")]
struct Readme;
