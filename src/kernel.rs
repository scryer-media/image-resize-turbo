//! Which vector code runs, and what this CPU can run.
//!
//! In a build with `--cfg image_resize_turbo_cpu_level`, the variable
//! `IMAGE_RESIZE_TURBO_CPU_LEVEL` names the kernel that [`Kernel::best`]
//! gives, so that one machine can test every path. `cargo xtask ci
//! test-levels` does that.

/// The code that runs a resize. Every kernel gives the same bytes.
///
/// [`ResizeOptions`](crate::ResizeOptions) picks the best one for this CPU, so
/// naming one is for tests and measurements.
#[non_exhaustive]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Kernel {
    /// Portable Rust, on every target.
    Portable,
    /// Arm NEON, on AArch64.
    Neon,
    /// SSE2, on every x86-64 CPU.
    Sse2,
    /// SSSE3, on x86-64 CPUs that have it.
    Ssse3,
    /// AVX2, on x86-64 CPUs that have it and SSSE3.
    Avx2,
    /// AVX2 with AVX-VNNI's fused multiply-add, on x86-64 CPUs that have
    /// both.
    AvxVnni,
    /// AVX-512F, BW and VL, on x86-64 CPUs that have them and AVX2.
    Avx512,
}

impl Kernel {
    /// Every kernel, whatever this CPU can run.
    pub const ALL: &[Self] = &[
        Self::Portable,
        Self::Neon,
        Self::Sse2,
        Self::Ssse3,
        Self::Avx2,
        Self::AvxVnni,
        Self::Avx512,
    ];

    /// The kernels this CPU can run, from the oldest to the newest. The
    /// portable one is always there.
    #[must_use]
    pub fn available() -> Vec<Self> {
        let mut kernels = vec![Self::Portable];
        if cfg!(target_arch = "aarch64") {
            kernels.push(Self::Neon);
        }
        #[cfg(target_arch = "x86_64")]
        {
            kernels.push(Self::Sse2);
            if has_ssse3() {
                kernels.push(Self::Ssse3);
            }
            if has_avx2() {
                kernels.push(Self::Avx2);
            }
            if has_avx_vnni() {
                kernels.push(Self::AvxVnni);
            }
            if has_avx512() {
                kernels.push(Self::Avx512);
            }
        }
        kernels
    }

    /// The kernel a resize runs unless it is told otherwise: the last of
    /// [`Self::available`]. It is never the portable one on x86-64 or
    /// AArch64, which always have SSE2 or NEON.
    #[cfg(not(image_resize_turbo_cpu_level))]
    #[must_use]
    pub fn best() -> Self {
        Self::detect()
    }

    /// The kernel a resize runs unless it is told otherwise: the one that the
    /// variable names, or else the last of [`Self::available`].
    #[cfg(image_resize_turbo_cpu_level)]
    #[must_use]
    pub fn best() -> Self {
        static BEST: std::sync::OnceLock<Kernel> = std::sync::OnceLock::new();
        *BEST.get_or_init(|| match std::env::var("IMAGE_RESIZE_TURBO_CPU_LEVEL") {
            Ok(name) => held_to(&name),
            Err(_) => Self::detect(),
        })
    }

    fn detect() -> Self {
        *Self::available().last().unwrap_or(&Self::Portable)
    }

    /// The kernel's name, in lower case: `portable`, `neon`, `sse2`, `ssse3`,
    /// `avx2`, `avx-vnni` or `avx512`.
    #[must_use]
    pub fn name(self) -> &'static str {
        match self {
            Self::Portable => "portable",
            Self::Neon => "neon",
            Self::Sse2 => "sse2",
            Self::Ssse3 => "ssse3",
            Self::Avx2 => "avx2",
            Self::AvxVnni => "avx-vnni",
            Self::Avx512 => "avx512",
        }
    }

    /// The kernel called `name`, as [`Self::name`] gives it, whether or not
    /// this CPU can run it.
    #[must_use]
    pub fn from_name(name: &str) -> Option<Self> {
        Self::ALL.iter().copied().find(|k| k.name() == name)
    }

    /// Whether this CPU can run this kernel.
    #[must_use]
    pub fn is_available(self) -> bool {
        Self::available().contains(&self)
    }
}

/// Whether this host can run the SSSE3 passes.
#[cfg(target_arch = "x86_64")]
pub(crate) fn has_ssse3() -> bool {
    std::arch::is_x86_feature_detected!("ssse3")
}

/// Whether this host can run the AVX2 passes (which also use SSSE3).
#[cfg(target_arch = "x86_64")]
pub(crate) fn has_avx2() -> bool {
    has_ssse3() && std::arch::is_x86_feature_detected!("avx2")
}

/// Whether this host can run the AVX-VNNI passes (AVX2 with `vpdpwssd`).
#[cfg(target_arch = "x86_64")]
pub(crate) fn has_avx_vnni() -> bool {
    has_avx2() && std::arch::is_x86_feature_detected!("avxvnni")
}

/// Whether this host can run the AVX-512 passes: F, BW and VL, and AVX2.
#[cfg(target_arch = "x86_64")]
pub(crate) fn has_avx512() -> bool {
    has_avx2()
        && std::arch::is_x86_feature_detected!("avx512f")
        && std::arch::is_x86_feature_detected!("avx512bw")
        && std::arch::is_x86_feature_detected!("avx512vl")
}

/// The kernel called `name`.
///
/// # Panics
///
/// If there is none, or this CPU cannot run it: a test that was to run some
/// code must not pass by running other code.
#[cfg(any(test, image_resize_turbo_cpu_level))]
fn held_to(name: &str) -> Kernel {
    let Some(kernel) = Kernel::from_name(name) else {
        let names: Vec<_> = Kernel::ALL.iter().map(|kernel| kernel.name()).collect();
        panic!("no kernel is called '{name}'; there are {names:?}");
    };
    assert!(kernel.is_available(), "this CPU has no {name}");
    kernel
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn every_kernel_is_found_by_its_name() {
        for &kernel in Kernel::ALL {
            assert_eq!(Kernel::from_name(kernel.name()), Some(kernel));
        }
        assert_eq!(Kernel::from_name("Portable"), None);
    }

    #[test]
    fn the_best_kernel_is_one_this_cpu_has() {
        assert!(Kernel::Portable.is_available());
        assert!(Kernel::best().is_available());
        for kernel in Kernel::available() {
            assert_eq!(held_to(kernel.name()), kernel);
        }
    }

    #[test]
    #[should_panic(expected = "no kernel is called 'mmx'")]
    fn an_unknown_kernel_is_refused() {
        held_to("mmx");
    }

    #[test]
    #[cfg(not(target_arch = "aarch64"))]
    #[should_panic(expected = "this CPU has no neon")]
    fn a_kernel_the_cpu_lacks_is_refused() {
        held_to("neon");
    }
}
