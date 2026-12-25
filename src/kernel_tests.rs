//! The kernels against the portable passes, and the row interface.

use crate::{
    Kernel, OpaqueResize, PixelLayout, PlaneResize, ResizeError, ResizeOptions, RgbaImage, RowSink,
    SinkError, TranslucentResize,
    opaque::{
        across_scalar, down_scalar, pair_row_scalar, rgb_to_rgba_scalar,
        single::{across, down, pair_row, plane, widen},
    },
    taps::fixed_taps,
};

/// Options that run `kernel`.
pub(crate) fn with(kernel: Kernel) -> ResizeOptions {
    ResizeOptions::new().with_kernel(kernel)
}

/// Packed RGBA through the resize for pictures with alpha.
pub(crate) fn resize_translucent(
    kernel: Kernel,
    (width, height): (u32, u32),
    rgba: &[u8],
    sizes: &[(u32, u32)],
) -> Vec<RgbaImage> {
    let mut resize = TranslucentResize::new((width, height), sizes, &with(kernel)).unwrap();
    for row in rgba.chunks_exact(width as usize * 4) {
        resize.push(row).unwrap();
    }
    resize.finish().unwrap()
}

/// An opaque RGBA picture of noise beside hard-edged bars, so the lobes
/// overshoot.
pub(crate) fn picture(width: u32, height: u32) -> Vec<u8> {
    picture_with(width, height, |_, _| 255)
}

/// [`picture`] with the given alpha.
pub(crate) fn picture_with(width: u32, height: u32, alpha: impl Fn(u32, u32) -> u8) -> Vec<u8> {
    let mut state = 0x2545_F491u32;
    let mut bytes = Vec::with_capacity(width as usize * height as usize * 4);
    for y in 0..height {
        for x in 0..width {
            state ^= state << 13;
            state ^= state >> 17;
            state ^= state << 5;
            let [a, b, _, _] = state.to_le_bytes();
            let bar = if (x / 11) % 2 == 0 { 250 } else { 5 };
            bytes.extend([
                a,
                (x * 255 / width) as u8,
                if y % 17 < 8 { bar } else { b },
                alpha(x, y),
            ]);
        }
    }
    bytes
}

/// A row of a plane is filtered by every kernel as the portable code does it,
/// for windows that end on a whole step, a half and none, and outputs that are
/// not a multiple of four.
#[test]
fn kernels_filter_a_plane_as_the_portable_code_does() {
    for (from, to) in [
        (2000, 250),
        (500, 249),
        (203, 101),
        (203, 406),
        (1000, 71),
        (99, 98),
        (9, 7),
        (5, 2),
        (3, 10),
        (1, 6),
    ] {
        for source in [
            picture(from, 1).iter().step_by(4).copied().collect(),
            vec![255; from as usize],
            (0..from).map(|x| (x / 7 % 2 * 255) as u8).collect(),
        ] {
            let source: Vec<u8> = source;
            let plain = plane(Kernel::Portable, from, to, &source);
            for kernel in Kernel::available() {
                let fast = plane(kernel, from, to, &source);
                assert_eq!(fast, plain, "{} {from} to {to}", kernel.name());
            }
        }
    }
}

/// Every vector kernel this CPU can run does the portable passes' integer
/// arithmetic with the same rounding, so it agrees bit for bit, for RGBA
/// and RGB rows alike. Kernels the CPU lacks are not run here.
#[test]
fn fixed_point_simd_kernels_match_scalar_exactly() {
    for kernel in Kernel::available() {
        if kernel != Kernel::Portable {
            kernel_matches_scalar(kernel);
        }
    }
    fn kernel_matches_scalar(kernel: Kernel) {
        let mut state = 0x9E37_79B9u32;
        let mut next = move || {
            state ^= state << 13;
            state ^= state >> 17;
            state ^= state << 5;
            state
        };
        fn both<const L: usize>(kernel: Kernel, from: u32, to: u32, source: &[u8]) -> Vec<i16> {
            let fast = across::<L>(kernel, from, to, source);
            let plain = across::<L>(Kernel::Portable, from, to, source);
            assert_eq!(
                fast,
                plain,
                "{} across {L} lanes {from} to {to}",
                kernel.name()
            );
            plain
        }
        for (from, to) in [
            (2000, 250),
            (2000, 70),
            // 122 taps (124 padded): wide bodies end on a partial step.
            (2000, 100),
            (3840, 1280),
            (203, 406),
            (203, 101),
            (9, 9),
            (7, 3),
            (5, 2),
        ] {
            let source: Vec<u8> = (0..from as usize * 4).map(|_| next() as u8).collect();
            let rgb: Vec<u8> = source
                .as_chunks::<4>()
                .0
                .iter()
                .flat_map(|p| [p[0], p[1], p[2]])
                .collect();
            let four = both::<4>(kernel, from, to, &source);
            let three = both::<3>(kernel, from, to, &rgb);
            let dropped: Vec<i16> = four
                .as_chunks::<4>()
                .0
                .iter()
                .flat_map(|p| [p[0], p[1], p[2]])
                .collect();
            assert_eq!(three, dropped, "RGB lanes {from} to {to}");
            let taps = fixed_taps(from, to, false);
            // Padding to whole steps changes no sum.
            let mut unpadded = vec![0i16; to as usize * 4];
            across_scalar::<4>(&taps, &source, &mut unpadded);
            assert_eq!(four, unpadded, "padding changed {from} to {to}");
            // Tails past every vector width: 16-, 8- and 4-wide loops, and
            // the 32- and 64-wide AVX-512 ones.
            for width in [4 * 37, 3 * 37 + 2, 43, 77, 64 * 3 + 61] {
                let ring: Vec<i16> = (0..taps.len * width)
                    .map(|_| (next() % 20000) as i16 - 2000)
                    .collect();
                // Ring rows in a rotated order, as a ring hands them over.
                let rows: Vec<usize> = (0..taps.len).map(|r| (r + 1) % taps.len * width).collect();
                let weights = &taps.weights[..taps.len];
                let (mut fast, mut plain) = (vec![0u8; width], vec![0u8; width]);
                down(kernel, &ring, &rows, weights, &mut fast);
                down_scalar(&ring, &rows, weights, &mut plain);
                assert_eq!(
                    fast,
                    plain,
                    "{} down {from} to {to}, width {width}",
                    kernel.name()
                );
            }
        }
        // Widening and pairing, with tails past each vector width.
        for pixels in [0, 1, 5, 6, 16, 21, 37, 203] {
            let rgb: Vec<u8> = (0..pixels * 3).map(|_| next() as u8).collect();
            let (mut fast, mut plain) = (vec![0u8; pixels * 4], vec![0u8; pixels * 4]);
            widen(kernel, &rgb, &mut fast);
            rgb_to_rgba_scalar(&rgb, &mut plain);
            assert_eq!(fast, plain, "{} widen {pixels} pixels", kernel.name());
            let rgba = plain;
            let len = pixels.next_multiple_of(2) * 4 + 8;
            let (mut fast, mut plain) = (vec![0i16; len], vec![0i16; len]);
            if pair_row::<4>(kernel, &rgba, &mut fast).is_some() {
                pair_row_scalar::<4>(&rgba, &mut plain);
                assert_eq!(fast, plain, "{} pair RGBA {pixels} pixels", kernel.name());
                let (mut fast, mut plain) = (vec![0i16; len], vec![0i16; len]);
                pair_row::<3>(kernel, &rgb, &mut fast);
                pair_row_scalar::<3>(&rgb, &mut plain);
                assert_eq!(fast, plain, "{} pair RGB {pixels} pixels", kernel.name());
            }
        }
    }
}

/// RGB rows give the same bytes as the same opaque picture pushed as
/// RGBA, on every kernel this machine has, and a resize refuses rows of
/// the wrong length or count.
#[test]
fn fixed_point_rgb_rows_match_rgba_rows() {
    let (w, h) = (203, 157);
    let rgba = &picture(w, h);
    let rgb: Vec<u8> = rgba
        .as_chunks::<4>()
        .0
        .iter()
        .flat_map(|p| [p[0], p[1], p[2]])
        .collect();
    let sizes = [
        (406, 314),
        (101, 78),
        (9, 157),
        (203, 7),
        (1, 1),
        (203, 157),
    ];
    let push = |kernel, layout: PixelLayout, data: &[u8]| {
        let mut resize = OpaqueResize::new(layout, (w, h), &sizes, &with(kernel)).unwrap();
        for row in data.chunks_exact(w as usize * layout.bytes_per_pixel()) {
            resize.push(row).unwrap();
        }
        resize.finish().unwrap()
    };
    let expected = push(Kernel::Portable, PixelLayout::Rgba, rgba);
    for kernel in Kernel::available() {
        assert_eq!(
            push(kernel, PixelLayout::Rgba, rgba),
            expected,
            "{} RGBA",
            kernel.name()
        );
        assert_eq!(
            push(kernel, PixelLayout::Rgb, &rgb),
            expected,
            "{} RGB",
            kernel.name()
        );
    }

    let mut resize =
        OpaqueResize::new(PixelLayout::Rgb, (w, h), &sizes, &ResizeOptions::new()).unwrap();
    match resize.push(&rgba[..w as usize * 4]) {
        Err(ResizeError::RowLength { expected, actual }) => {
            assert_eq!((expected, actual), (w as usize * 3, w as usize * 4));
        }
        other => panic!("{other:?}"),
    }
    resize.push(&rgb[..w as usize * 3]).unwrap();
    match resize.finish() {
        Err(ResizeError::RowCount { expected, pushed }) => {
            assert_eq!((expected, pushed), (h, 1));
        }
        other => panic!("{other:?}"),
    }
    assert!(matches!(
        OpaqueResize::new(PixelLayout::Rgb, (w, h), &[(0, 1)], &ResizeOptions::new()),
        Err(ResizeError::TargetEmpty)
    ));
}

/// A target's rows handed to a sink are its picture's, for every kernel, at
/// sizes that change both sides, one side and neither, in one resize.
#[test]
fn rows_handed_to_sinks_are_the_picture_of_each_size() {
    struct Rows(Vec<u8>);
    impl RowSink for Rows {
        fn push_row(&mut self, rgb: &[u8]) -> Result<(), SinkError> {
            self.0.extend_from_slice(rgb);
            Ok(())
        }
    }
    let source = (37u32, 29u32);
    let rgb: Vec<u8> = (0..37 * 29 * 3).map(|i| (i * 89 % 251) as u8).collect();
    let sizes = [(18, 14), (37, 11), (12, 29), (37, 29), (50, 40)];
    for kernel in Kernel::available() {
        let mut pictures =
            OpaqueResize::new(PixelLayout::Rgb, source, &sizes, &with(kernel)).unwrap();
        let mut sinks = sizes.map(|_| Rows(Vec::new()));
        let targets = sizes
            .into_iter()
            .zip(&mut sinks)
            .map(|(size, sink)| (size, sink as &mut dyn RowSink))
            .collect();
        let mut rows = OpaqueResize::with_sinks(source, targets, &with(kernel)).unwrap();
        for row in rgb.as_chunks::<{ 37 * 3 }>().0 {
            pictures.push(row).unwrap();
            rows.push(row).unwrap();
        }
        assert!(rows.finish().unwrap().is_empty());
        for (picture, sink) in pictures.finish().unwrap().iter().zip(&sinks) {
            let pixels = picture.as_bytes().as_chunks::<4>().0;
            let expected: Vec<u8> = pixels.iter().flat_map(|p| [p[0], p[1], p[2]]).collect();
            assert!(expected == sink.0, "{} {picture:?}", kernel.name());
        }
    }
}

/// Every kernel's premultiplied passes give the portable ones' bytes, on
/// opaque, translucent, holed, clear and tiny pictures, on extreme values
/// (lanes at both ends, sums at the limits of their halves) and at sizes
/// that take every tail and whole taps.
#[test]
fn fixed_point_alpha_kernels_match_scalar_exactly() {
    // Full colour beside nothing, and the alpha levels nearest each end.
    let ends = [0u8, 1, 2, 128, 253, 254, 255];
    let mut extremes = Vec::with_capacity(67 * 45 * 4);
    for y in 0..45u32 {
        for x in 0..67u32 {
            let edge = if (x / 3 + y / 2) % 2 == 0 { 255 } else { 0 };
            let a = ends[((x * 5 + y * 3) % 7) as usize];
            extremes.extend([edge, 255 - edge, (x * 31 % 256) as u8, a]);
        }
    }
    let pictures = [
        ("opaque", 203, 157, picture(203, 157)),
        (
            "translucent",
            203,
            157,
            picture_with(203, 157, |x, y| ((x * 7 + y * 3) % 256) as u8),
        ),
        (
            "holes",
            203,
            157,
            picture_with(
                203,
                157,
                |x, y| if (x / 9 + y / 7) % 3 == 0 { 0 } else { 255 },
            ),
        ),
        ("clear", 64, 48, picture_with(64, 48, |_, _| 0)),
        ("tiny", 5, 3, picture_with(5, 3, |x, _| (x * 60) as u8)),
        ("extremes", 67, 45, extremes),
        (
            "noise",
            37,
            29,
            picture_with(37, 29, |x, y| ((x * 97 + y * 53) % 256) as u8),
        ),
    ];
    for kernel in Kernel::available() {
        if kernel == Kernel::Portable {
            continue;
        }
        for (name, w, h, bytes) in &pictures {
            let (w, h): (u32, u32) = (*w, *h);
            let sizes = [
                (w / 2, h / 2),
                (w / 8, h / 8),
                (1, 1),
                (w, h / 3),
                (w * 2, h + 7),
                (w - 1, h - 1),
                (w / 29 + 1, h / 29 + 1),
                (w + 1, h + 1),
                (w * 3 + 1, h * 2),
                (w, h),
                (w.div_ceil(3), h),
            ]
            .map(|(w, h)| (w.max(1), h.max(1)));
            let want = resize_translucent(Kernel::Portable, (w, h), bytes, &sizes);
            for ((size, want), got) in
                sizes
                    .iter()
                    .zip(&want)
                    .zip(resize_translucent(kernel, (w, h), bytes, &sizes))
            {
                assert!(
                    want.as_bytes() == got.as_bytes(),
                    "{} {name} {size:?}",
                    kernel.name()
                );
            }
        }
    }
}

/// A plane is resized as each channel of a picture is, by every kernel.
#[test]
fn a_plane_resizes_as_the_channel_of_a_picture() {
    let (width, height) = (97_u32, 61_u32);
    let source: Vec<u8> = (0..width * height)
        .map(|i| (i.wrapping_mul(2_654_435_761) >> 24) as u8)
        .collect();
    for kernel in Kernel::available() {
        for to in [(20, 13), (97, 30), (40, 61), (97, 61), (150, 90), (1, 1)] {
            let mut plane = PlaneResize::new((width, height), to, &with(kernel)).unwrap();
            let mut picture =
                OpaqueResize::new(PixelLayout::Rgb, (width, height), &[to], &with(kernel)).unwrap();
            let mut ours = Vec::new();
            for row in source.chunks_exact(width as usize) {
                plane.push(row, |row| ours.extend_from_slice(row)).unwrap();
                let rgb: Vec<u8> = row.iter().flat_map(|&v| [v; 3]).collect();
                picture.push(&rgb).unwrap();
            }
            plane.finish().unwrap();
            let theirs = picture.finish().unwrap().remove(0);
            let theirs: Vec<u8> = theirs.as_bytes().chunks(4).map(|p| p[2]).collect();
            assert!(ours == theirs, "{kernel:?} {to:?}");
        }
    }
}

/// The alpha of a row pushed to an opaque resize does not reach the result, by
/// any kernel, whether the size changes or not.
#[test]
fn an_opaque_resize_does_not_use_the_alpha() {
    let (w, h) = (61, 43);
    let opaque = picture(w, h);
    let other = picture_with(w, h, |x, y| (x * 5 + y * 11) as u8);
    let sizes = [(30, 21), (61, 43), (61, 20), (90, 43), (100, 70)];
    let push = |kernel, data: &[u8]| {
        let mut resize =
            OpaqueResize::new(PixelLayout::Rgba, (w, h), &sizes, &with(kernel)).unwrap();
        for row in data.chunks_exact(w as usize * 4) {
            resize.push(row).unwrap();
        }
        resize.finish().unwrap()
    };
    let expected = push(Kernel::Portable, &opaque);
    for kernel in Kernel::available() {
        assert!(push(kernel, &other) == expected, "{}", kernel.name());
    }
}
