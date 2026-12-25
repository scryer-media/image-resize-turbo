//! Resizes of pictures that are in memory.

use crate::{
    ImageView, OpaqueResize, PlaneResize, ResizeError, ResizeOptions, RgbaImage, TranslucentResize,
    picture::{check_rows, row_bytes, rows},
};

/// Resizes a picture to `size`, a width and a height.
///
/// A picture whose every pixel is opaque is resized as [`OpaqueResize`] does
/// it, and any other as [`TranslucentResize`] does. An opaque picture resized to
/// its own size comes out as it was.
///
/// # Errors
///
/// When a side of `size` is zero or too small for the source, or the resize
/// would hold more than [`ResizeOptions::max_memory`].
///
/// ```
/// use image_resize_turbo::{ImageView, PixelLayout, ResizeOptions, resize};
///
/// let pixels = [200, 100, 50].repeat(64 * 48);
/// let picture = ImageView::new(PixelLayout::Rgb, &pixels, 64, 48)?;
/// let small = resize(picture, (32, 24), &ResizeOptions::new())?;
/// assert_eq!(small.as_bytes().len(), 32 * 24 * 4);
/// # Ok::<(), image_resize_turbo::ResizeError>(())
/// ```
pub fn resize(
    picture: ImageView<'_>,
    size: (u32, u32),
    options: &ResizeOptions,
) -> Result<RgbaImage, ResizeError> {
    // One picture for one size.
    let mut pictures = resize_many(picture, &[size], options)?;
    Ok(pictures.swap_remove(0))
}

/// Resizes a picture to each of `sizes`, a width and a height each, in one pass
/// over its rows. The pictures are those [`resize`] gives, in the order of the
/// sizes.
///
/// # Errors
///
/// Those of [`resize`], for any of the sizes. [`ResizeOptions::max_memory`]
/// bounds all of them together.
pub fn resize_many(
    picture: ImageView<'_>,
    sizes: &[(u32, u32)],
    options: &ResizeOptions,
) -> Result<Vec<RgbaImage>, ResizeError> {
    let source = (picture.width(), picture.height());
    if picture.is_opaque() {
        let mut resize = OpaqueResize::new(picture.layout(), source, sizes, options)?;
        for row in picture.rows() {
            resize.push(row)?;
        }
        resize.finish()
    } else {
        let mut resize = TranslucentResize::new(source, sizes, options)?;
        for row in picture.rows() {
            resize.push(row)?;
        }
        resize.finish()
    }
}

/// Resizes a single plane of one byte a pixel, whose rows follow each other with
/// nothing in between, from `from` pixels to `to`, each a width and a height.
/// The result has one byte a pixel and nothing between its rows.
///
/// # Errors
///
/// When a side is zero, `plane` is not exactly as long as `from` says, `to` is
/// too small for the source, or the resize with its result would hold more than
/// [`ResizeOptions::max_memory`].
///
/// ```
/// use image_resize_turbo::{ResizeOptions, resize_plane};
///
/// let small = resize_plane(&[90; 64 * 48], (64, 48), (32, 24), &ResizeOptions::new())?;
/// assert_eq!(small, [90; 32 * 24]);
/// # Ok::<(), image_resize_turbo::ResizeError>(())
/// ```
pub fn resize_plane(
    plane: &[u8],
    from: (u32, u32),
    to: (u32, u32),
    options: &ResizeOptions,
) -> Result<Vec<u8>, ResizeError> {
    let row = row_bytes(1, from.0)?;
    check_rows(plane.len(), row, from.1, row)?;
    // The rows fit: `check_rows` found so many bytes in `plane`.
    let expected = row * from.1 as usize;
    if plane.len() != expected {
        return Err(ResizeError::BufferLength {
            expected,
            actual: plane.len(),
        });
    }
    let mut resize = PlaneResize::whole(from, to, options)?;
    let mut out = Vec::with_capacity(to.0 as usize * to.1 as usize);
    for row in rows(plane, row, from.1, row) {
        resize.push(row, |row| out.extend_from_slice(row))?;
    }
    resize.finish()?;
    Ok(out)
}
