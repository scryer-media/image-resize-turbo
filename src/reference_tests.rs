//! The fixed-point resizes against the whole-picture `f64` reference, and
//! their taps against a builder that makes the whole table first.

use crate::{
    ImageView, Kernel, PixelLayout, ResizeOptions,
    kernel_tests::{picture, picture_with, resize_translucent},
    reference::lanczos3_gamma,
    resize_many,
    taps::{MAX_REDUCTION, fixed_taps, fixed_taps_at},
};

/// Packed RGBA with its width and height.
type Picture = (u32, u32, Vec<u8>);

fn view((width, height, rgba): &Picture) -> ImageView<'_> {
    ImageView::new(PixelLayout::Rgba, rgba, *width, *height).unwrap()
}

fn largest_difference(a: &[u8], b: &[u8]) -> u8 {
    a.as_chunks::<4>()
        .0
        .iter()
        .zip(b.as_chunks::<4>().0)
        // Colour under zero alpha is not shown.
        .map(|(a, b)| {
            let channels = if a[3] == 0 && b[3] == 0 { 3..4 } else { 0..4 };
            channels.map(|c| a[c].abs_diff(b[c])).max().unwrap_or(0)
        })
        .max()
        .unwrap_or(0)
}

fn sources() -> [(&'static str, Picture); 5] {
    [
        ("opaque", (203, 157, picture(203, 157))),
        (
            "translucent",
            (
                203,
                157,
                picture_with(203, 157, |x, y| ((x * 7 + y * 3) % 256) as u8),
            ),
        ),
        (
            "holes",
            (
                203,
                157,
                picture_with(
                    203,
                    157,
                    |x, y| if (x / 9 + y / 7) % 3 == 0 { 0 } else { 255 },
                ),
            ),
        ),
        ("clear", (64, 48, picture_with(64, 48, |_, _| 0))),
        ("tiny", (5, 3, picture_with(5, 3, |x, _| (x * 60) as u8))),
    ]
}

fn sizes(w: u32, h: u32) -> [(u32, u32); 6] {
    [
        (w / 2, h / 2),
        (w / 8, h / 8),
        (1, 1),
        (w, h / 3),
        (w * 2, h + 7),
        (w - 1, h - 1),
    ]
    .map(|(w, h)| (w.max(1), h.max(1)))
}

/// Fixed-point Lanczos3 for opaque pictures against the `f64` gamma
/// reference.
#[test]
fn fixed_point_stays_within_a_level_of_the_f64_reference() {
    let opaque = [
        ("opaque", (203, 157, picture(203, 157))),
        ("tiny", (5, 3, picture(5, 3))),
        ("bars", {
            // Full-range hard edges every few pixels: the most overshoot.
            let mut bytes = Vec::with_capacity(240 * 180 * 4);
            for (y, x) in (0..180).flat_map(|y| (0..240).map(move |x| (y, x))) {
                let v = if (x / 3 + y / 5) % 2 == 0 { 255 } else { 0 };
                bytes.extend([v, 255 - v, if x % 7 < 3 { 255 } else { 0 }, 255]);
            }
            (240, 180, bytes)
        }),
    ];
    for (name, source) in &opaque {
        let view = view(source);
        let (w, h) = (view.width(), view.height());
        let mut sizes = sizes(w, h).to_vec();
        sizes.push((w / 29 + 1, h / 29 + 1));
        for (size, new) in sizes
            .iter()
            .zip(resize_many(view, &sizes, &ResizeOptions::new()).unwrap())
        {
            let reference = lanczos3_gamma(view, *size);
            let off = largest_difference(&reference, new.as_bytes());
            assert!(off <= 1, "{name} {size:?}: {off}");
            assert!(
                new.as_bytes()
                    .as_chunks::<4>()
                    .0
                    .iter()
                    .all(|p| p[3] == 255)
            );
        }
    }
}

/// Premultiplied fixed-point Lanczos3 for pictures with alpha against the
/// `f64` gamma reference, on every source including the opaque ones.
#[test]
fn fixed_point_alpha_stays_within_a_level_of_the_f64_reference() {
    for (name, source) in &sources() {
        let view = view(source);
        let (w, h) = (view.width(), view.height());
        let mut sizes = sizes(w, h).to_vec();
        sizes.push((w / 29 + 1, h / 29 + 1));
        for (size, new) in sizes.iter().zip(resize_translucent(
            Kernel::Portable,
            (w, h),
            &source.2,
            &sizes,
        )) {
            let reference = lanczos3_gamma(view, *size);
            let off = largest_difference(&reference, new.as_bytes());
            assert!(off <= 1, "{name} {size:?}: {off}");
        }
    }
}

/// The fixed taps built one output at a time match, byte for byte, a
/// builder that first makes the whole `f64` table.
#[test]
fn fixed_taps_match_the_whole_table_builder() {
    fn whole_table(from: u32, to: u32, pad: bool) -> (usize, Vec<usize>, Vec<i16>) {
        fn sinc(x: f64) -> f64 {
            if x == 0.0 {
                1.0
            } else {
                let a = x * std::f64::consts::PI;
                a.sin() / a
            }
        }
        let weight = |x: f64| {
            let x = x.abs();
            if x < 3.0 {
                sinc(x) * sinc(x / 3.0)
            } else {
                0.0
            }
        };
        let ratio = f64::from(from) / f64::from(to);
        let scale = ratio.max(1.0);
        let support = 3.0 * scale;
        let len = ((2.0 * support).ceil() as usize + 2).min(from as usize);
        let mut starts = Vec::with_capacity(to as usize);
        let mut real = vec![0f64; to as usize * len];
        for (i, slot) in real.chunks_exact_mut(len).enumerate() {
            let centre = (i as f64 + 0.5) * ratio;
            let left = ((centre - support).floor().max(0.0) as usize).min(from as usize - 1);
            let right = ((centre + support).ceil() as usize).clamp(left + 1, from as usize);
            let start = left.min(from as usize - len);
            let raw: Vec<f64> = (left..right)
                .map(|x| weight((x as f64 + 0.5 - centre) / scale))
                .collect();
            let sum: f64 = raw.iter().sum();
            for (x, w) in (left..right).zip(raw) {
                slot[x - start] = if sum != 0.0 { w / sum } else { w };
            }
            starts.push(start);
        }
        let one = 1i32 << 14;
        let padded = len.next_multiple_of(4);
        let stride = if pad && padded <= from as usize {
            padded
        } else {
            len
        };
        let mut weights = Vec::with_capacity(starts.len() * stride);
        let mut moved = Vec::with_capacity(starts.len());
        for (slot, &start) in real.chunks_exact(len).zip(&starts) {
            let mut fixed: Vec<i32> = slot
                .iter()
                .map(|w| (w * f64::from(one)).round() as i32)
                .collect();
            let sum: i32 = fixed.iter().sum();
            if sum != 0 {
                let largest = (0..len).max_by_key(|&i| fixed[i].abs()).unwrap_or(0);
                fixed[largest] += one - sum;
            }
            let new_start = start.min(from as usize - stride);
            let lead = start - new_start;
            weights.extend(std::iter::repeat_n(0i16, lead));
            weights.extend(fixed.iter().map(|&w| w as i16));
            weights.extend(std::iter::repeat_n(0i16, stride - len - lead));
            moved.push(new_start);
        }
        (stride, moved, weights)
    }
    let pairs = [
        (2000, 1280),
        (2000, 500),
        (2000, 250),
        (2000, 70),
        (3000, 375),
        (3000, 105),
        (3840, 1280),
        (2160, 720),
        (1600, 250),
        (640, 100),
        (203, 406),
        (203, 101),
        (157, 7),
        (9, 9),
        (7, 3),
        (5, 2),
        (3, 1),
        (1, 1),
        (1, 5),
        (2, 9),
    ];
    for (from, to) in pairs {
        for pad in [false, true] {
            let new = fixed_taps(from, to, pad);
            let (len, starts, weights) = whole_table(from, to, pad);
            assert_eq!(new.len, len, "{from} to {to}, pad {pad}");
            assert_eq!(new.starts, starts, "{from} to {to}, pad {pad}");
            assert_eq!(new.weights, weights, "{from} to {to}, pad {pad}");
        }
    }
}

/// Every weight fits an `i16` and every output's weights sum to one, from the
/// strongest reduction to an enlargement, with the 14-bit weights of the opaque
/// resize and the 15-bit ones for alpha, whose windows with a weight above one
/// are short.
#[test]
fn weights_fit_and_sum_to_one_at_every_ratio() {
    let mut pairs: Vec<(u32, u32)> = (1..40).flat_map(|f| (1..60).map(move |t| (f, t))).collect();
    for ratio in [100, 499, 936, 1024, 1500, 2047, 3000, 4095, MAX_REDUCTION] {
        pairs.extend([(ratio, 1), (ratio * 3 - 1, 3), (ratio * 7, 7)]);
    }
    for (from, to) in pairs {
        let taps = fixed_taps(from, to, true);
        for weights in taps.weights.chunks_exact(taps.len) {
            let sum: i32 = weights.iter().map(|&w| i32::from(w)).sum();
            assert_eq!(sum, 1 << 14, "{from} to {to}");
        }
        let one = 1 << 15;
        let mut whole = Vec::new();
        let (taps, left) = match fixed_taps_at(from, to, false, 15, true, None) {
            Some(taps) => (taps, one),
            None => {
                let taps = fixed_taps_at(from, to, false, 15, true, Some(&mut whole)).unwrap();
                assert!(taps.len <= 16, "{from} to {to}: {} taps", taps.len);
                (taps, 0)
            }
        };
        for weights in taps.weights.chunks_exact(taps.len) {
            let sum: i32 = weights.iter().map(|&w| i32::from(w)).sum();
            assert_eq!(-sum, left, "{from} to {to}");
        }
    }
}
