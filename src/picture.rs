//! Pictures as the caller has them, and as a resize gives them.

use std::fmt;

use crate::ResizeError;

/// What the bytes of a pixel are, 8 bits each, in the stored sRGB values.
#[non_exhaustive]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum PixelLayout {
    /// Three bytes: red, green, blue.
    Rgb,
    /// Four bytes: red, green, blue, alpha. The colours are not multiplied by
    /// the alpha.
    Rgba,
}

impl PixelLayout {
    /// Bytes for each pixel.
    #[must_use]
    pub const fn bytes_per_pixel(self) -> usize {
        match self {
            Self::Rgb => 3,
            Self::Rgba => 4,
        }
    }
}

/// A picture in the caller's memory: rows from the top, each from the left.
#[derive(Clone, Copy)]
pub struct ImageView<'a> {
    layout: PixelLayout,
    data: &'a [u8],
    width: u32,
    height: u32,
    /// Bytes of a row.
    row: usize,
    stride: usize,
}

impl<'a> ImageView<'a> {
    /// A picture whose rows follow each other with nothing in between.
    ///
    /// # Errors
    ///
    /// When a side is zero, or `data` is not exactly as long as the picture.
    pub fn new(
        layout: PixelLayout,
        data: &'a [u8],
        width: u32,
        height: u32,
    ) -> Result<Self, ResizeError> {
        let row = row_bytes(layout.bytes_per_pixel(), width)?;
        let view = Self::with_stride(layout, data, width, height, row)?;
        // The lengths fit: `with_stride` found so many bytes in `data`.
        let expected = row * height as usize;
        if data.len() != expected {
            return Err(ResizeError::BufferLength {
                expected,
                actual: data.len(),
            });
        }
        Ok(view)
    }

    /// A picture whose rows start `stride` bytes after each other, such as a
    /// part of a larger one. `data` starts with the first pixel. The bytes
    /// between the rows are not read, and the last row needs none after it.
    ///
    /// # Errors
    ///
    /// When a side is zero, a row is longer than the stride, or `data` ends
    /// before the picture does.
    pub fn with_stride(
        layout: PixelLayout,
        data: &'a [u8],
        width: u32,
        height: u32,
        stride: usize,
    ) -> Result<Self, ResizeError> {
        let row = row_bytes(layout.bytes_per_pixel(), width)?;
        check_rows(data.len(), row, height, stride)?;
        Ok(Self {
            layout,
            data,
            width,
            height,
            row,
            stride,
        })
    }

    /// What the bytes of a pixel are.
    #[must_use]
    pub fn layout(&self) -> PixelLayout {
        self.layout
    }

    /// Pixels in a row.
    #[must_use]
    pub fn width(&self) -> u32 {
        self.width
    }

    /// Rows.
    #[must_use]
    pub fn height(&self) -> u32 {
        self.height
    }

    /// Whether every pixel is opaque: always for RGB, and for RGBA when every
    /// alpha is 255. This reads the picture.
    #[must_use]
    pub fn is_opaque(&self) -> bool {
        match self.layout {
            PixelLayout::Rgb => true,
            PixelLayout::Rgba => self
                .rows()
                // The alphas of a few pixels at once, which is a vector of
                // them or two for the compiler.
                .all(|row| {
                    let (chunks, rest) = row.as_chunks::<64>();
                    let least = |pixels: &[u8]| {
                        let alphas = pixels.as_chunks::<4>().0.iter().map(|pixel| pixel[3]);
                        alphas.fold(255, |all, alpha| all & alpha)
                    };
                    chunks.iter().all(|chunk| least(chunk) == 255) && least(rest) == 255
                }),
        }
    }

    /// The bytes of each row, top first.
    pub fn rows(&self) -> impl Iterator<Item = &'a [u8]> + use<'a> {
        rows(self.data, self.row, self.height, self.stride)
    }
}

impl fmt::Debug for ImageView<'_> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("ImageView")
            .field("layout", &self.layout)
            .field("width", &self.width)
            .field("height", &self.height)
            .field("stride", &self.stride)
            .finish_non_exhaustive()
    }
}

/// The bytes of a row of `width` pixels.
pub(crate) fn row_bytes(pixel: usize, width: u32) -> Result<usize, ResizeError> {
    if width == 0 {
        return Err(ResizeError::SourceEmpty);
    }
    let width = usize::try_from(width).map_err(|_| ResizeError::TooLarge)?;
    width.checked_mul(pixel).ok_or(ResizeError::TooLarge)
}

/// Checks that `len` bytes hold `height` rows of `row` bytes, `stride` apart.
/// `row` is not zero.
pub(crate) fn check_rows(
    len: usize,
    row: usize,
    height: u32,
    stride: usize,
) -> Result<(), ResizeError> {
    if height == 0 {
        return Err(ResizeError::SourceEmpty);
    }
    if stride < row {
        return Err(ResizeError::StrideTooSmall { row, stride });
    }
    let expected = usize::try_from(height - 1)
        .ok()
        .and_then(|above| above.checked_mul(stride))
        .and_then(|above| above.checked_add(row))
        .ok_or(ResizeError::TooLarge)?;
    if len < expected {
        return Err(ResizeError::BufferLength {
            expected,
            actual: len,
        });
    }
    Ok(())
}

/// The rows of a picture that [`check_rows`] has passed.
pub(crate) fn rows(
    data: &[u8],
    row: usize,
    height: u32,
    stride: usize,
) -> impl Iterator<Item = &[u8]> {
    data.chunks(stride)
        .take(height as usize)
        .map(move |line| &line[..row])
}

/// A resized picture: RGBA, 8 bits each, rows from the top with nothing in
/// between, the colours not multiplied by the alpha.
#[derive(Clone, PartialEq, Eq)]
pub struct RgbaImage {
    width: u32,
    height: u32,
    data: Vec<u8>,
    opaque: bool,
}

impl RgbaImage {
    pub(crate) fn new(width: u32, height: u32, data: Vec<u8>, opaque: bool) -> Self {
        debug_assert_eq!(data.len(), width as usize * height as usize * 4);
        Self {
            width,
            height,
            data,
            opaque,
        }
    }

    /// Pixels in a row.
    #[must_use]
    pub fn width(&self) -> u32 {
        self.width
    }

    /// Rows.
    #[must_use]
    pub fn height(&self) -> u32 {
        self.height
    }

    /// Whether the picture was resized as an opaque one, so that every alpha is
    /// 255. The result of a resize with alpha is never marked opaque, whatever
    /// its pixels are.
    #[must_use]
    pub fn is_opaque(&self) -> bool {
        self.opaque
    }

    /// The bytes: four for each pixel.
    #[must_use]
    pub fn as_bytes(&self) -> &[u8] {
        &self.data
    }

    /// The bytes, without a copy.
    #[must_use]
    pub fn into_vec(self) -> Vec<u8> {
        self.data
    }
}

impl fmt::Debug for RgbaImage {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("RgbaImage")
            .field("width", &self.width)
            .field("height", &self.height)
            .field("opaque", &self.opaque)
            .finish_non_exhaustive()
    }
}
