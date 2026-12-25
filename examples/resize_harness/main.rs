//! Checks and times the resize on this CPU.
//!
//! ```text
//! cargo run --release --locked --example resize_harness
//! ```
//!
//! It prints the CPU's features and the kernel a resize runs, checks every
//! kernel this CPU can run against the portable one byte for byte (exit status 1
//! on any mismatch), then times a few opaque cases with their peak heap, with
//! source rows pushed as RGBA and as RGB, and a picture with alpha
//! (`lanes=alpha`). The pictures are made up. Nothing is read from the network
//! or written to disk.
//!
//! `--check` leaves out the times. `--kernel NAME` times that kernel instead of
//! the best one; a known kernel this CPU lacks prints a `SKIP` line and exits 0.
//! Every kernel the CPU lacks gets a `SKIP` line.
//!
//! Every result is one line of `KEY=value` fields after a tag (`CPU`,
//! `KERNEL`, `CHECK`, `RESULT`, `SKIP`), for scripts to collect.

use std::{process::ExitCode, time::Instant};

use image_resize_turbo::{
    Kernel, OpaqueResize, PixelLayout, ResizeOptions, RgbaImage, TranslucentResize,
};

mod counting;

#[global_allocator]
static ALLOCATOR: counting::Counting = counting::Counting;

const WARMUP: usize = 3;
const ITERATIONS: usize = 21;

fn main() -> ExitCode {
    let mut kernel_name = None;
    let mut check_only = false;
    let mut args = std::env::args().skip(1);
    while let Some(arg) = args.next() {
        match arg.as_str() {
            "--kernel" => kernel_name = args.next(),
            _ if arg.starts_with("--kernel=") => {
                kernel_name = Some(arg["--kernel=".len()..].to_string());
            }
            "--check" => check_only = true,
            _ => {
                eprintln!("unexpected argument {arg:?}; there are --check and --kernel NAME");
                return ExitCode::from(2);
            }
        }
    }

    println!(
        "CPU arch={} features={}",
        std::env::consts::ARCH,
        cpu_features().join(",")
    );
    let available = Kernel::available();
    let best = Kernel::best();
    let selected = match kernel_name.as_deref() {
        None => best,
        Some(name) => match Kernel::from_name(name) {
            Some(kernel) if kernel.is_available() => kernel,
            Some(kernel) => {
                println!("SKIP kernel={} reason=cpu-lacks-it", kernel.name());
                return ExitCode::SUCCESS;
            }
            None => {
                let names: Vec<_> = Kernel::ALL.iter().map(|k| k.name()).collect();
                eprintln!("unknown kernel {name:?}; known: {}", names.join(", "));
                return ExitCode::from(2);
            }
        },
    };
    for kernel in Kernel::ALL.iter().filter(|k| !k.is_available()) {
        println!("SKIP kernel={} reason=cpu-lacks-it", kernel.name());
    }
    println!(
        "KERNEL best={} available={} selected={}",
        best.name(),
        available
            .iter()
            .map(|k| k.name())
            .collect::<Vec<_>>()
            .join(","),
        selected.name()
    );

    let cases = [
        Case::new("portrait", photo(2000, 3000, 1), &[250, 70]),
        Case::new("landscape", photo(3840, 2160, 2), &[1280]),
    ];
    let logo = Case::new("logo", translucent(1600, 640, 4), &[800, 400]);

    // Every kernel and row layout against portable RGBA, on the cases and on
    // small and odd sizes where the edge handling differs.
    let odd = Case::new("odd", photo(203, 7, 3), &[406, 101, 9, 1]);
    let mut mismatches = 0;
    let odd_logo = Case::new("odd-logo", translucent(203, 7, 5), &[406, 101, 9, 1]);
    for &kernel in available.iter().filter(|&&k| k != Kernel::Portable) {
        for case in [&logo, &odd_logo] {
            for &size in &case.sizes {
                let same = case.resize_alpha(Kernel::Portable, size).as_bytes()
                    == case.resize_alpha(kernel, size).as_bytes();
                mismatches += usize::from(!same);
                println!(
                    "CHECK kernel={} lanes=alpha case={} size={}x{}->{}x{} result={}",
                    kernel.name(),
                    case.name,
                    case.picture.width,
                    case.picture.height,
                    size.0,
                    size.1,
                    if same { "match" } else { "MISMATCH" }
                );
            }
        }
    }
    for &kernel in &available {
        for lanes in [PixelLayout::Rgba, PixelLayout::Rgb] {
            if (kernel, lanes) == (Kernel::Portable, PixelLayout::Rgba) {
                continue;
            }
            for case in cases.iter().chain([&odd]) {
                for &size in &case.sizes {
                    let want = case.resize(Kernel::Portable, PixelLayout::Rgba, size);
                    let got = case.resize(kernel, lanes, size);
                    let same = want.as_bytes() == got.as_bytes();
                    mismatches += usize::from(!same);
                    println!(
                        "CHECK kernel={} lanes={} case={} size={}x{}->{}x{} result={}",
                        kernel.name(),
                        lanes_name(lanes),
                        case.name,
                        case.picture.width,
                        case.picture.height,
                        size.0,
                        size.1,
                        if same { "match" } else { "MISMATCH" }
                    );
                }
            }
        }
    }

    if mismatches > 0 {
        eprintln!("{mismatches} kernel output(s) differ from the portable kernel's");
        return ExitCode::FAILURE;
    }
    if check_only {
        return ExitCode::SUCCESS;
    }

    for case in &cases {
        for &size in &case.sizes {
            for lanes in [PixelLayout::Rgba, PixelLayout::Rgb] {
                let run = || case.resize(selected, lanes, size);
                let (median, min) = time(run);
                let (_, peak) = counting::peak(run);
                println!(
                    "RESULT kernel={} lanes={} case={} size={}x{}->{}x{} median_ms={median:.3} min_ms={min:.3} peak_bytes={peak}",
                    selected.name(),
                    lanes_name(lanes),
                    case.name,
                    case.picture.width,
                    case.picture.height,
                    size.0,
                    size.1
                );
            }
        }
    }

    for &size in &logo.sizes {
        let (median, min) = time(|| logo.resize_alpha(selected, size));
        let (_, peak) = counting::peak(|| logo.resize_alpha(selected, size));
        println!(
            "RESULT kernel={} lanes=alpha case={} size={}x{}->{}x{} median_ms={median:.3} min_ms={min:.3} peak_bytes={peak}",
            selected.name(),
            logo.name,
            logo.picture.width,
            logo.picture.height,
            size.0,
            size.1
        );
    }

    ExitCode::SUCCESS
}

fn lanes_name(layout: PixelLayout) -> &'static str {
    match layout {
        PixelLayout::Rgb => "rgb",
        _ => "rgba",
    }
}

/// Packed RGBA.
struct Picture {
    width: u32,
    height: u32,
    rgba: Vec<u8>,
}

fn with(kernel: Kernel) -> ResizeOptions {
    ResizeOptions::new().with_kernel(kernel)
}

/// The height that keeps the shape of a picture at a width.
fn scaled_height(width: u32, height: u32, to: u32) -> u32 {
    let scaled = (u64::from(height) * u64::from(to) + u64::from(width) / 2) / u64::from(width);
    (scaled as u32).max(1)
}

struct Case {
    name: &'static str,
    picture: Picture,
    /// The same pixels packed as RGB, as a decoder of an opaque format
    /// would hand them over.
    rgb: Vec<u8>,
    sizes: Vec<(u32, u32)>,
}

impl Case {
    fn new(name: &'static str, picture: Picture, widths: &[u32]) -> Self {
        let sizes = widths
            .iter()
            .map(|&w| {
                let h = scaled_height(picture.width, picture.height, w);
                (w, h)
            })
            .collect();
        let rgb = picture
            .rgba
            .as_chunks::<4>()
            .0
            .iter()
            .flat_map(|p| [p[0], p[1], p[2]])
            .collect();
        Self {
            name,
            picture,
            rgb,
            sizes,
        }
    }

    /// The case resized to `size`, its rows pushed as `layout`.
    fn resize(&self, kernel: Kernel, layout: PixelLayout, size: (u32, u32)) -> RgbaImage {
        let (width, height) = (self.picture.width, self.picture.height);
        let source = match layout {
            PixelLayout::Rgb => &self.rgb,
            _ => &self.picture.rgba,
        };
        let mut resize =
            OpaqueResize::new(layout, (width, height), &[size], &with(kernel)).expect("sizes");
        for row in source.chunks_exact(width as usize * layout.bytes_per_pixel()) {
            resize.push(row).expect("row");
        }
        resize.finish().expect("rows").remove(0)
    }

    /// The case resized to `size` through the premultiplied resize.
    fn resize_alpha(&self, kernel: Kernel, size: (u32, u32)) -> RgbaImage {
        let (width, height) = (self.picture.width, self.picture.height);
        let mut resize =
            TranslucentResize::new((width, height), &[size], &with(kernel)).expect("sizes");
        for row in self.picture.rgba.chunks_exact(width as usize * 4) {
            resize.push(row).expect("row");
        }
        resize.finish().expect("rows").remove(0)
    }
}

/// Median and fastest milliseconds of `run`, after a warm-up.
fn time<T>(mut run: impl FnMut() -> T) -> (f64, f64) {
    for _ in 0..WARMUP {
        std::hint::black_box(run());
    }
    let mut samples: Vec<f64> = (0..ITERATIONS)
        .map(|_| {
            let start = Instant::now();
            std::hint::black_box(run());
            start.elapsed().as_secs_f64() * 1000.0
        })
        .collect();
    samples.sort_by(f64::total_cmp);
    (samples[ITERATIONS / 2], samples[0])
}

/// A deterministic opaque photo-like picture: smooth gradients, a few hard
/// edges and fine noise, so every tap does real work.
fn photo(width: u32, height: u32, seed: u32) -> Picture {
    let mut state = seed.wrapping_mul(0x9E37_79B9) | 1;
    let mut data = Vec::with_capacity(width as usize * height as usize * 4);
    for y in 0..height {
        for x in 0..width {
            state ^= state << 13;
            state ^= state >> 17;
            state ^= state << 5;
            let noise = (state & 0x0f) as i32 - 8;
            let edge = if (x / 97 + y / 131) % 2 == 0 { 40 } else { -40 };
            let r = (x * 200 / width) as i32 + edge + noise;
            let g = (y * 200 / height) as i32 - edge + noise;
            let b = ((x + y) * 160 / (width + height)) as i32 + noise;
            data.extend([r, g, b].map(|c| c.clamp(0, 255) as u8));
            data.push(255);
        }
    }
    Picture {
        width,
        height,
        rgba: data,
    }
}

/// [`photo`] as a logo: bands of full and zero alpha with soft ramps
/// between them, so every alpha level and fully clear pixels occur.
fn translucent(width: u32, height: u32, seed: u32) -> Picture {
    let mut data = photo(width, height, seed).rgba;
    for (i, pixel) in data.as_chunks_mut::<4>().0.iter_mut().enumerate() {
        let (x, y) = ((i % width as usize) as u32, (i / width as usize) as u32);
        let band = (x + y / 2) % 96;
        pixel[3] = match band {
            0..32 => 255,
            32..48 => (255 - (band - 32) * 16) as u8,
            48..80 => 0,
            _ => ((band - 80) * 16) as u8,
        };
    }
    Picture {
        width,
        height,
        rgba: data,
    }
}

fn cpu_features() -> Vec<&'static str> {
    #[allow(unused_mut)]
    let mut found = Vec::new();
    #[cfg(target_arch = "aarch64")]
    {
        use std::arch::is_aarch64_feature_detected as has;
        if has!("neon") {
            found.push("neon");
        }
        if has!("dotprod") {
            found.push("dotprod");
        }
        if has!("i8mm") {
            found.push("i8mm");
        }
        if has!("sve2") {
            found.push("sve2");
        }
    }
    #[cfg(target_arch = "x86_64")]
    {
        macro_rules! detect {
            ($($feature:tt),*) => {
                $(if std::arch::is_x86_feature_detected!($feature) {
                    found.push($feature);
                })*
            };
        }
        detect!(
            "ssse3", "sse4.1", "avx2", "fma", "avxvnni", "avx512f", "avx512bw", "avx512vl"
        );
    }
    found
}
