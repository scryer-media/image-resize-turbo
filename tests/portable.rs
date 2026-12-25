//! Every resize on small pictures with the portable kernel, compared with
//! recorded bytes. Small enough for Miri.

use image_resize_turbo::{
    ImageView, Kernel, OpaqueResize, PixelLayout, ResizeOptions, RowSink, SinkError,
    TranslucentResize, resize_plane,
};

fn options() -> ResizeOptions {
    ResizeOptions::new().with_kernel(Kernel::Portable)
}

/// 9 by 7 pixels of RGBA.
fn source() -> Vec<u8> {
    (0..9 * 7 * 4u32)
        .map(|i| (i * i * 37 % 256) as u8)
        .collect()
}

const SIZES: [(u32, u32); 4] = [(4, 3), (9, 7), (13, 7), (9, 11)];

/// FNV-1a.
fn hash(bytes: &[u8]) -> u64 {
    bytes.iter().fold(0xCBF2_9CE4_8422_2325, |hash, &byte| {
        (hash ^ u64::from(byte)).wrapping_mul(0x0100_0000_01B3)
    })
}

struct Rows(Vec<u8>);

impl RowSink for Rows {
    fn push_row(&mut self, rgb: &[u8]) -> Result<(), SinkError> {
        self.0.extend_from_slice(rgb);
        Ok(())
    }
}

#[test]
fn an_opaque_picture() {
    let rgba = source();
    let rgb: Vec<u8> = rgba
        .as_chunks::<4>()
        .0
        .iter()
        .flat_map(|p| [p[0], p[1], p[2]])
        .collect();
    let view = ImageView::new(PixelLayout::Rgba, &rgba, 9, 7).unwrap();
    let mut pictures = OpaqueResize::new(PixelLayout::Rgba, (9, 7), &SIZES, &options()).unwrap();
    view.rows().for_each(|row| pictures.push(row).unwrap());
    let pictures = pictures.finish().unwrap();
    let hashes: Vec<u64> = pictures
        .iter()
        .map(|picture| hash(picture.as_bytes()))
        .collect();
    assert_eq!(hashes, OPAQUE);

    let mut sinks = SIZES.map(|_| Rows(Vec::new()));
    let targets = SIZES.into_iter().zip(&mut sinks);
    let targets = targets
        .map(|(size, sink)| (size, sink as &mut dyn RowSink))
        .collect();
    let mut rows = OpaqueResize::with_sinks((9, 7), targets, &options()).unwrap();
    rgb.chunks_exact(27).for_each(|row| rows.push(row).unwrap());
    rows.finish().unwrap();
    for (picture, sink) in pictures.iter().zip(&sinks) {
        let pixels = picture.as_bytes().as_chunks::<4>().0;
        assert!(pixels.iter().flat_map(|p| &p[..3]).eq(&sink.0));
    }
}

#[test]
fn a_picture_with_alpha() {
    let mut resize = TranslucentResize::new((9, 7), &SIZES, &options()).unwrap();
    source()
        .chunks_exact(36)
        .for_each(|row| resize.push(row).unwrap());
    let pictures = resize.finish().unwrap();
    let hashes: Vec<u64> = pictures
        .iter()
        .map(|picture| hash(picture.as_bytes()))
        .collect();
    assert_eq!(hashes, ALPHA);
}

#[test]
fn a_plane() {
    let plane = &source()[..63];
    let hashes = SIZES.map(|size| hash(&resize_plane(plane, (9, 7), size, &options()).unwrap()));
    assert_eq!(hashes, PLANE);
}

const OPAQUE: [u64; 4] = [
    0x6F6D_5CCA_6B35_4419,
    0xA57C_DD60_D950_0D13,
    0x465C_7E7F_6D8A_FE9F,
    0xAC7D_7FFB_391F_3E6C,
];
const ALPHA: [u64; 4] = [
    0x48FA_343C_FBB7_D7CC,
    0xC393_134A_3715_F989,
    0xB1F0_6442_0879_59B7,
    0x5D7F_C668_9712_7C11,
];
const PLANE: [u64; 4] = [
    0x605E_0220_BBC4_B270,
    0xD662_0BB2_1247_9962,
    0x75C9_35F2_1C66_3E7B,
    0x58DB_C56E_9228_7264,
];
