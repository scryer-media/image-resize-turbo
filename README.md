# image-resize-turbo

[![ci](https://github.com/scryer-media/image-resize-turbo/actions/workflows/ci.yml/badge.svg)](https://github.com/scryer-media/image-resize-turbo/actions/workflows/ci.yml)
[![crates.io](https://img.shields.io/crates/v/image-resize-turbo.svg)](https://crates.io/crates/image-resize-turbo)
[![docs.rs](https://docs.rs/image-resize-turbo/badge.svg)](https://docs.rs/image-resize-turbo)

Lanczos image resizing for Rust, with no dependencies and no C in the build.

- Resizes a picture in memory, or one that comes a row at a time without
  holding it.
- Makes several sizes in one pass over the source.
- Works out what a resize may hold before it allocates, and refuses one that is
  over the limit.
- Has vector code for x86-64 and AArch64, chosen when the program runs. Every
  processor gives the same bytes.

The filter is Lanczos with three lobes. It works on the stored sRGB values, 8
bits a channel, in fixed point. Colours are weighted by alpha, so transparent
pixels add none.

## Use

```toml
[dependencies]
image-resize-turbo = "0.1"
```

The build needs Rust 1.94 or newer and nothing else. There are no feature flags.

```rust
use image_resize_turbo::{ImageView, PixelLayout, ResizeError, ResizeOptions, resize};

/// RGBA of a picture, row by row, at half its size.
fn halve(rgba: &[u8], width: u32, height: u32) -> Result<Vec<u8>, ResizeError> {
    let picture = ImageView::new(PixelLayout::Rgba, rgba, width, height)?;
    let size = (width.div_ceil(2), height.div_ceil(2));
    Ok(resize(picture, size, &ResizeOptions::new())?.into_vec())
}
```

## Whole pictures and rows

| Source | In memory | A row at a time |
| --- | --- | --- |
| RGB, or RGBA that is opaque | `resize`, `resize_many` | `OpaqueResize` |
| RGBA with alpha | `resize`, `resize_many` | `TranslucentResize` |
| one plane, such as grey | `resize_plane` | `PlaneResize` |

`ImageView::with_stride` takes a picture with bytes between its rows, or a part of
a larger one. `resize` and `resize_many` look at the alpha to see which of the two
resizes a picture needs. The results are RGBA, with nothing between the rows.

A decoder can push its rows as it makes them. No source row is kept, only a few
filtered rows, or sums of them, whatever the height of the filter:

```rust
use image_resize_turbo::{OpaqueResize, PixelLayout, ResizeError, ResizeOptions, RgbaImage};

/// Two sizes of a picture whose RGB rows come one by one.
fn thumbnails<'a>(
    rows: impl Iterator<Item = &'a [u8]>,
    source: (u32, u32),
) -> Result<Vec<RgbaImage>, ResizeError> {
    let sizes = [(320, 240), (80, 60)];
    let mut resize = OpaqueResize::new(PixelLayout::Rgb, source, &sizes, &ResizeOptions::new())?;
    for row in rows {
        resize.push(row)?;
    }
    resize.finish()
}
```

With `OpaqueResize::with_sinks` the finished rows go to a `RowSink` as RGB, for
example an encoder, and the result is not held either. `with_sinks_for` is the same
for a source whose rows come as RGBA:

```rust
use image_resize_turbo::{OpaqueResize, ResizeError, ResizeOptions, RowSink, SinkError};

/// Writes the rows of a binary PPM file.
struct Rows<W>(W);

impl<W: std::io::Write> RowSink for Rows<W> {
    fn push_row(&mut self, rgb: &[u8]) -> Result<(), SinkError> {
        Ok(self.0.write_all(rgb)?)
    }
}

let mut file = Vec::new();
let mut sink = Rows(&mut file);
let options = ResizeOptions::new();
let mut resize = OpaqueResize::with_sinks((64, 48), vec![((32, 24), &mut sink)], &options)?;
for _ in 0..48 {
    resize.push(&[200; 64 * 3])?;
}
resize.finish()?;
assert_eq!(file, [200; 32 * 24 * 3]);
# Ok::<(), ResizeError>(())
```

## Limits

A size of zero, a buffer or a row of the wrong length and a row too many give a
`ResizeError`. So does a resize that may hold more than
`ResizeOptions::max_memory`, 1 GiB unless set, without the source. A side can
become at most 4,096 times smaller, as the weights are not exact enough beyond
that.

## Processors

| Architecture | Kernels |
| --- | --- |
| x86-64 | SSE2, SSSE3, AVX2, AVX-VNNI, AVX-512 (F, BW and VL) |
| AArch64 | NEON |
| any | portable |

`Kernel::best` is the one that runs unless `ResizeOptions::with_kernel` names
another. This checks the kernels of a machine against the portable one, and times
the best:

```sh
cargo run --release --locked --example resize_harness
```

## Safety

`unsafe` code is in the vector kernels and the calls to them.
[docs/unsafe.md](https://github.com/scryer-media/image-resize-turbo/blob/main/docs/unsafe.md)
says what kinds there are and what checks each.

## Licence

`MIT OR Apache-2.0`, at your option: [LICENSE-MIT](LICENSE-MIT) or
[LICENSE-APACHE](LICENSE-APACHE).
