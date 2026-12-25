//! What a resize holds, against what `ResizeOptions::with_max_memory` allows
//! it. The one test is alone here because it counts the heap of the process.

use image_resize_turbo::{
    OpaqueResize, PixelLayout, PlaneResize, ResizeError, ResizeOptions, RowSink, SinkError,
    TranslucentResize,
};

#[path = "../examples/resize_harness/counting.rs"]
mod counting;

#[global_allocator]
static ALLOCATOR: counting::Counting = counting::Counting;

struct Nothing;

impl RowSink for Nothing {
    fn push_row(&mut self, _: &[u8]) -> Result<(), SinkError> {
        Ok(())
    }
}

/// With the least memory a resize agrees to, it holds no more than that.
#[test]
fn a_resize_holds_no_more_than_it_may() {
    type Size = (u32, u32);
    type Resize = fn(Size, Size, &ResizeOptions) -> Result<(), ResizeError>;
    let resizes: [(&str, Resize); 4] = [
        ("opaque", |source, size, options| {
            let mut resize = OpaqueResize::new(PixelLayout::Rgba, source, &[size], options)?;
            let row = vec![9; source.0 as usize * 4];
            (0..source.1).try_for_each(|_| resize.push(&row))?;
            resize
                .finish()
                .map(|pictures| assert_eq!(pictures.len(), 1))
        }),
        ("sink", |source, size, options| {
            let mut sink = Nothing;
            let mut resize = OpaqueResize::with_sinks(source, vec![(size, &mut sink)], options)?;
            let row = vec![9; source.0 as usize * 3];
            (0..source.1).try_for_each(|_| resize.push(&row))?;
            resize.finish().map(|pictures| assert!(pictures.is_empty()))
        }),
        ("alpha", |source, size, options| {
            let mut resize = TranslucentResize::new(source, &[size], options)?;
            let row = vec![9; source.0 as usize * 4];
            (0..source.1).try_for_each(|_| resize.push(&row))?;
            resize
                .finish()
                .map(|pictures| assert_eq!(pictures.len(), 1))
        }),
        ("plane", |source, size, options| {
            let mut resize = PlaneResize::new(source, size, options)?;
            let row = vec![9; source.0 as usize];
            (0..source.1).try_for_each(|_| resize.push(&row, |_| ()))?;
            resize.finish()
        }),
    ];
    for (name, resize) in resizes {
        for (source, size) in [
            ((1, 1), (1, 1)),
            ((3, 2), (200, 300)),
            ((301, 203), (150, 101)),
            ((301, 203), (301, 20)),
            ((301, 203), (30, 203)),
            ((5000, 7), (3, 7)),
            ((7, 5000), (7, 3)),
            ((200, 100), (199, 99)),
        ] {
            let none = ResizeOptions::new().with_max_memory(0);
            let Err(ResizeError::MemoryLimit { required, limit: 0 }) = resize(source, size, &none)
            else {
                panic!("{name} {source:?} to {size:?}");
            };
            let required = usize::try_from(required).unwrap();
            let short = ResizeOptions::new().with_max_memory(required - 1);
            assert!(resize(source, size, &short).is_err());
            let options = ResizeOptions::new().with_max_memory(required);
            let (result, peak) = counting::peak(|| resize(source, size, &options));
            result.unwrap();
            // The row this test pushes is the source's, not the resize's.
            let row = source.0 as usize * if name == "sink" { 3 } else { 4 };
            assert!(
                peak <= required + row,
                "{name} {source:?} to {size:?}: held {peak}, said {required}"
            );
        }
    }
}
