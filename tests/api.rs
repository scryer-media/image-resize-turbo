//! The public interface: whole pictures and rows, with every kind of source,
//! and what is refused.

use image_resize_turbo::{
    ImageView, Kernel, OpaqueResize, PixelLayout, PlaneResize, ResizeError, ResizeOptions, RowSink,
    SinkError, TranslucentResize, resize, resize_many, resize_plane,
};

/// RGBA of a pattern without a flat spot, with alpha from 0 to 255.
fn pattern(width: u32, height: u32) -> Vec<u8> {
    let mut bytes = Vec::new();
    for y in 0..height {
        for x in 0..width {
            bytes.extend([
                (x * 7 + y * 3) as u8,
                (x * 2 + y * 11) as u8,
                (x * y) as u8,
                (x * 5 + y * 13) as u8,
            ]);
        }
    }
    bytes
}

fn opaque(mut rgba: Vec<u8>) -> Vec<u8> {
    for pixel in rgba.as_chunks_mut::<4>().0 {
        pixel[3] = 255;
    }
    rgba
}

fn without_alpha(rgba: &[u8]) -> Vec<u8> {
    let pixels = rgba.as_chunks::<4>().0;
    pixels.iter().flat_map(|p| [p[0], p[1], p[2]]).collect()
}

const SIZES: [(u32, u32); 5] = [(48, 30), (13, 9), (97, 61), (1, 1), (150, 90)];

/// A whole picture is resized as its rows are, by the opaque resize when every
/// pixel is opaque and by the other one when not, and a part of a picture as
/// the same pixels by themselves.
#[test]
fn whole_pictures_and_rows_give_the_same() {
    let options = ResizeOptions::new();
    let (width, height) = (97, 61);
    let translucent = pattern(width, height);
    let solid = opaque(translucent.clone());
    for (bytes, is_opaque) in [(&solid, true), (&translucent, false)] {
        let stride = width as usize * 4;
        let whole = ImageView::new(PixelLayout::Rgba, bytes, width, height).unwrap();
        let part = &bytes[5 * stride + 10 * 4..];
        let part = ImageView::with_stride(PixelLayout::Rgba, part, 40, 30, stride).unwrap();
        for view in [whole, part] {
            assert_eq!(view.is_opaque(), is_opaque);
            let source = (view.width(), view.height());
            let got = resize_many(view, &SIZES, &options).unwrap();
            let want = if is_opaque {
                let mut rows =
                    OpaqueResize::new(PixelLayout::Rgba, source, &SIZES, &options).unwrap();
                view.rows().for_each(|row| rows.push(row).unwrap());
                rows.finish().unwrap()
            } else {
                let mut rows = TranslucentResize::new(source, &SIZES, &options).unwrap();
                view.rows().for_each(|row| rows.push(row).unwrap());
                rows.finish().unwrap()
            };
            assert_eq!(got, want);
            for (&size, picture) in SIZES.iter().zip(&got) {
                assert_eq!((picture.width(), picture.height()), size);
                assert_eq!(picture.is_opaque(), is_opaque);
                assert_eq!(&resize(view, size, &options).unwrap(), picture);
            }
            let packed: Vec<u8> = view.rows().flatten().copied().collect();
            let alone = ImageView::new(PixelLayout::Rgba, &packed, source.0, source.1).unwrap();
            assert_eq!(resize_many(alone, &SIZES, &options).unwrap(), got);
            if is_opaque {
                let same = resize(view, source, &options).unwrap();
                assert_eq!(
                    same.into_vec(),
                    packed,
                    "a resize to the same size is a copy"
                );
                let rgb = without_alpha(&packed);
                let rgb = ImageView::new(PixelLayout::Rgb, &rgb, source.0, source.1).unwrap();
                assert_eq!(resize_many(rgb, &SIZES, &options).unwrap(), got);
            }
        }
    }
}

/// A plane is resized whole as it is by rows, and as a channel of a picture.
#[test]
fn a_whole_plane_is_a_channel_of_a_picture() {
    let options = ResizeOptions::new();
    let plane: Vec<u8> = (0..97 * 61).map(|i| (i * i % 251) as u8).collect();
    let rgb: Vec<u8> = plane.iter().flat_map(|&value| [value; 3]).collect();
    let view = ImageView::new(PixelLayout::Rgb, &rgb, 97, 61).unwrap();
    for size in SIZES {
        let got = resize_plane(&plane, (97, 61), size, &options).unwrap();
        let picture = resize(view, size, &options).unwrap();
        let green: Vec<u8> = picture
            .as_bytes()
            .as_chunks::<4>()
            .0
            .iter()
            .map(|p| p[1])
            .collect();
        assert_eq!(got, green, "{size:?}");
    }
}

/// Fully transparent pixels add no colour to the result, whatever colour they
/// carry: opaque blue next to transparent pixels of every colour stays pure
/// blue, and a wholly transparent picture resizes to transparent black.
#[test]
fn transparent_pixels_contribute_no_colour() {
    let options = ResizeOptions::new();
    let mut bytes = Vec::with_capacity(40 * 30 * 4);
    for y in 0..30u32 {
        for x in 0..40u32 {
            if (x + y / 3) % 2 == 0 {
                let seed = x * 7 + y * 13;
                bytes.extend_from_slice(&[(seed * 37) as u8, (seed * 59) as u8, 255, 0]);
            } else {
                bytes.extend_from_slice(&[0, 0, 255, 255]);
            }
        }
    }
    let split = ImageView::new(PixelLayout::Rgba, &bytes, 40, 30).unwrap();
    for size in [(20, 15), (17, 11), (5, 3), (1, 1), (40, 30)] {
        let resized = resize(split, size, &options).unwrap();
        let mut coloured = 0;
        for pixel in resized.as_bytes().as_chunks::<4>().0 {
            if pixel[3] == 0 {
                assert_eq!(*pixel, [0, 0, 0, 0], "{size:?}");
            } else {
                assert_eq!(&pixel[..3], &[0, 0, 255], "{size:?}: {pixel:?}");
                coloured += 1;
            }
        }
        assert!(coloured > 0, "{size:?}");
    }

    let clear = [200, 100, 50, 0].repeat(9 * 7);
    let clear = ImageView::new(PixelLayout::Rgba, &clear, 9, 7).unwrap();
    for size in [(3, 2), (4, 3), (9, 7)] {
        let resized = resize(clear, size, &options).unwrap();
        assert!(resized.as_bytes().iter().all(|&byte| byte == 0), "{size:?}");
    }
}

/// A flat picture stays flat, up to the strongest reduction.
#[test]
fn a_flat_picture_stays_flat() {
    let options = ResizeOptions::new();
    for (source, size) in [
        ((4096, 1), (1, 1)),
        ((1, 4096), (1, 1)),
        ((3, 8191), (5, 2)),
        ((8191, 3), (2, 5)),
        ((1, 1), (70, 50)),
    ] {
        for colour in [[0, 255, 77, 255], [9, 130, 254, 128]] {
            let bytes = colour.repeat(source.0 as usize * source.1 as usize);
            let view = ImageView::new(PixelLayout::Rgba, &bytes, source.0, source.1).unwrap();
            let resized = resize(view, size, &options).unwrap();
            for pixel in resized.as_bytes().as_chunks::<4>().0 {
                assert_eq!(*pixel, colour, "{source:?} to {size:?}");
            }
        }
    }
}

#[test]
fn a_buffer_has_to_fit_the_picture() {
    let bytes = [0; 48];
    let new = |len: usize, w, h| ImageView::new(PixelLayout::Rgba, &bytes[..len], w, h);
    assert!(new(48, 4, 3).is_ok());
    for len in [0, 47] {
        match new(len, 4, 3) {
            Err(ResizeError::BufferLength { expected, actual }) => {
                assert_eq!((expected, actual), (48, len));
            }
            other => panic!("{other:?}"),
        }
    }
    assert!(matches!(
        new(48, 4, 2),
        Err(ResizeError::BufferLength { expected: 32, .. })
    ));
    assert!(matches!(new(0, 0, 3), Err(ResizeError::SourceEmpty)));
    assert!(matches!(new(0, 4, 0), Err(ResizeError::SourceEmpty)));

    let strided =
        |len: usize, stride| ImageView::with_stride(PixelLayout::Rgb, &bytes[..len], 4, 3, stride);
    assert!(strided(12 * 3, 12).is_ok());
    assert!(strided(18 * 2 + 12, 18).is_ok());
    assert_eq!(strided(48, 13).unwrap().rows().count(), 3);
    assert!(matches!(
        strided(18 * 2 + 11, 18),
        Err(ResizeError::BufferLength {
            expected: 48,
            actual: 47
        })
    ));
    assert!(matches!(
        strided(48, 11),
        Err(ResizeError::StrideTooSmall {
            row: 12,
            stride: 11
        })
    ));
    // Sides and strides whose product no machine can hold.
    let huge = |w, h, stride| ImageView::with_stride(PixelLayout::Rgba, &bytes, w, h, stride);
    assert!(huge(u32::MAX, u32::MAX, usize::MAX).is_err());
    assert!(matches!(huge(1, 3, usize::MAX), Err(ResizeError::TooLarge)));
    assert!(ImageView::new(PixelLayout::Rgba, &bytes, u32::MAX, u32::MAX).is_err());
}

#[test]
fn a_plane_has_to_fit_its_size() {
    let options = ResizeOptions::new();
    let plane = |len: usize, from, to| resize_plane(&vec![7; len], from, to, &options);
    assert_eq!(plane(12, (4, 3), (2, 2)).unwrap(), [7; 4]);
    for len in [11, 13] {
        assert!(matches!(
            plane(len, (4, 3), (2, 2)),
            Err(ResizeError::BufferLength { expected: 12, actual }) if actual == len
        ));
    }
    assert!(matches!(
        plane(0, (0, 3), (2, 2)),
        Err(ResizeError::SourceEmpty)
    ));
    assert!(matches!(
        plane(0, (3, 0), (2, 2)),
        Err(ResizeError::SourceEmpty)
    ));
    assert!(matches!(
        plane(12, (4, 3), (2, 0)),
        Err(ResizeError::TargetEmpty)
    ));
    assert!(plane(12, (u32::MAX, u32::MAX), (2, 2)).is_err());
}

/// Every resize refuses the same sizes, before any row.
#[test]
fn sizes_are_checked_first() {
    let options = ResizeOptions::new();
    let small = ResizeOptions::new().with_max_memory(1000);
    let check = |source, size, options: &ResizeOptions, is: fn(&ResizeError) -> bool| {
        let errors = [
            OpaqueResize::new(PixelLayout::Rgb, source, &[(1, 1), size], options).unwrap_err(),
            TranslucentResize::new(source, &[(1, 1), size], options).unwrap_err(),
            PlaneResize::new(source, size, options).unwrap_err(),
            OpaqueResize::with_sinks(source, vec![(size, &mut Nothing)], options).unwrap_err(),
        ];
        for error in errors {
            assert!(is(&error), "{source:?} to {size:?}: {error:?}");
            assert!(!error.to_string().is_empty());
        }
    };
    let source_empty = |error: &ResizeError| matches!(error, ResizeError::SourceEmpty);
    let target_empty = |error: &ResizeError| matches!(error, ResizeError::TargetEmpty);
    let memory = |error: &ResizeError| matches!(error, ResizeError::MemoryLimit { .. });
    check((0, 5), (3, 3), &options, source_empty);
    check((5, 0), (3, 3), &options, source_empty);
    check((5, 5), (0, 3), &options, target_empty);
    check((5, 5), (3, 0), &options, target_empty);
    check((5, 5), (u32::MAX, u32::MAX), &options, memory);
    check((50, 50), (30, 30), &small, memory);
    let too_small = ResizeError::ReductionTooLarge { from: 5000, to: 1 }.to_string();
    let error = PlaneResize::new((5000, 5), (1, 5), &options).unwrap_err();
    assert_eq!(error.to_string(), too_small);
}

#[test]
fn a_kernel_the_cpu_lacks_is_refused() {
    for &kernel in Kernel::ALL {
        let options = ResizeOptions::new().with_kernel(kernel);
        let result = TranslucentResize::new((5, 5), &[(3, 3)], &options);
        if kernel.is_available() {
            assert!(result.is_ok());
        } else {
            match result {
                Err(ResizeError::KernelUnavailable(refused)) => assert_eq!(refused, kernel),
                other => panic!("{other:?}"),
            }
        }
    }
}

/// A row of the wrong length or one too many is refused and changes nothing,
/// and a resize that lacks rows has no result.
#[test]
fn rows_are_counted() {
    let options = ResizeOptions::new();
    let mut resize = TranslucentResize::new((4, 2), &[(2, 1)], &options).unwrap();
    resize.push(&[9; 16]).unwrap();
    assert!(matches!(
        resize.push(&[9; 12]),
        Err(ResizeError::RowLength {
            expected: 16,
            actual: 12
        })
    ));
    resize.push(&[9; 16]).unwrap();
    assert!(matches!(
        resize.push(&[9; 16]),
        Err(ResizeError::RowCount {
            expected: 2,
            pushed: 3
        })
    ));
    assert_eq!(resize.finish().unwrap().len(), 1);

    let mut resize = PlaneResize::new((4, 2), (2, 1), &options).unwrap();
    resize.push(&[9; 4], |_| ()).unwrap();
    assert!(matches!(
        resize.push(&[9; 5], |_| ()),
        Err(ResizeError::RowLength {
            expected: 4,
            actual: 5
        })
    ));
    assert!(matches!(
        resize.finish(),
        Err(ResizeError::RowCount {
            expected: 2,
            pushed: 1
        })
    ));

    let mut resize = OpaqueResize::new(PixelLayout::Rgb, (4, 1), &[], &options).unwrap();
    resize.push(&[9; 12]).unwrap();
    assert!(matches!(
        resize.push(&[9; 12]),
        Err(ResizeError::RowCount {
            expected: 1,
            pushed: 2
        })
    ));
    assert!(resize.finish().unwrap().is_empty());
}

struct Nothing;

impl RowSink for Nothing {
    fn push_row(&mut self, _: &[u8]) -> Result<(), SinkError> {
        Ok(())
    }
}

struct Collected(Vec<u8>);

impl RowSink for Collected {
    fn push_row(&mut self, rgb: &[u8]) -> Result<(), SinkError> {
        self.0.extend(rgb);
        Ok(())
    }
}

/// Sinks are given the colours of the pictures, for rows of either layout and
/// for a size that is the source's own, whatever the alpha of RGBA.
#[test]
fn sinks_take_rows_of_either_layout() {
    let source = (40, 30);
    let rgb: Vec<u8> = (0..40 * 30 * 3u32).map(|i| (i * i / 7) as u8).collect();
    let rgba: Vec<u8> = rgb
        .as_chunks::<3>()
        .0
        .iter()
        .flat_map(|&[r, g, b]| [r, g, b, r])
        .collect();
    let sizes = [(20, 15), (40, 30), (3, 2), (40, 7), (9, 30), (50, 60)];
    let options = ResizeOptions::new();
    for kernel in Kernel::available() {
        let options = options.clone().with_kernel(kernel);
        let mut pictures = OpaqueResize::new(PixelLayout::Rgb, source, &sizes, &options).unwrap();
        for row in rgb.chunks_exact(40 * 3) {
            pictures.push(row).unwrap();
        }
        let pictures = pictures.finish().unwrap();
        for (layout, bytes, row) in [
            (PixelLayout::Rgb, &rgb, 40 * 3),
            (PixelLayout::Rgba, &rgba, 40 * 4),
        ] {
            let mut sinks = sizes.map(|_| Collected(Vec::new()));
            let targets = sizes
                .into_iter()
                .zip(sinks.iter_mut().map(|sink| sink as &mut dyn RowSink))
                .collect();
            let mut resize =
                OpaqueResize::with_sinks_for(layout, source, targets, &options).unwrap();
            for row in bytes.chunks_exact(row) {
                resize.push(row).unwrap();
            }
            assert!(resize.finish().unwrap().is_empty());
            for ((sink, picture), size) in sinks.iter().zip(&pictures).zip(sizes) {
                let colours: Vec<u8> = picture
                    .as_bytes()
                    .as_chunks::<4>()
                    .0
                    .iter()
                    .flat_map(|&[r, g, b, _]| [r, g, b])
                    .collect();
                assert_eq!(sink.0, colours, "{layout:?} to {size:?}");
            }
        }
    }
}

/// Takes some rows and refuses the next.
struct Full {
    left: usize,
}

#[derive(Debug, PartialEq)]
struct NoRoom(u8);

impl std::fmt::Display for NoRoom {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("no room")
    }
}

impl std::error::Error for NoRoom {}

impl RowSink for Full {
    fn push_row(&mut self, _: &[u8]) -> Result<(), SinkError> {
        self.left = self.left.checked_sub(1).ok_or(NoRoom(7))?;
        Ok(())
    }
}

/// The error of a sink reaches the caller as it was, and ends the resize.
#[test]
fn an_error_of_a_sink_ends_the_resize() {
    let mut sink = Full { left: 2 };
    let mut resize =
        OpaqueResize::with_sinks((4, 9), vec![((4, 9), &mut sink)], &ResizeOptions::new()).unwrap();
    resize.push(&[1; 12]).unwrap();
    resize.push(&[1; 12]).unwrap();
    match resize.push(&[1; 12]) {
        Err(ResizeError::Sink(error)) => {
            assert_eq!(*error.downcast::<NoRoom>().unwrap(), NoRoom(7));
        }
        other => panic!("{other:?}"),
    }
    assert!(matches!(resize.push(&[1; 12]), Err(ResizeError::Stopped)));
    assert!(matches!(resize.finish(), Err(ResizeError::Stopped)));
}
