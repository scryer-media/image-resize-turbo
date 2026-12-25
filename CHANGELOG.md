# Changelog

## 0.1.0

The first release.

- `resize` and `resize_many` resize a whole picture of RGB or RGBA, with any
  distance between its rows, to one or more sizes.
- `resize_plane` resizes a whole plane of one byte a pixel.
- `OpaqueResize`, `TranslucentResize` and `PlaneResize` do the same a row at a
  time. `OpaqueResize` can hand the finished rows to a `RowSink`, from a
  source whose rows are RGB (`with_sinks`) or RGBA (`with_sinks_for`).
- `ResizeOptions` bounds the memory of a resize and can name the kernel.
- Kernels for SSE2, SSSE3, AVX2, AVX-VNNI, AVX-512 and NEON, and portable code
  that gives the same bytes.
