//! What a caller can choose.

use crate::Kernel;

/// How a resize is run. [`ResizeOptions::new`] is right for most callers.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ResizeOptions {
    kernel: Kernel,
    max_memory: usize,
}

impl ResizeOptions {
    /// The memory a resize may hold when nothing else is said: 1 GiB.
    pub const DEFAULT_MAX_MEMORY: usize = 1 << 30;

    /// The best kernel this CPU can run, and
    /// [`DEFAULT_MAX_MEMORY`](Self::DEFAULT_MAX_MEMORY).
    #[must_use]
    pub fn new() -> Self {
        Self {
            kernel: Kernel::best(),
            max_memory: Self::DEFAULT_MAX_MEMORY,
        }
    }

    /// Runs `kernel`. The result is the same for each. One that this CPU
    /// cannot run gives
    /// [`ResizeError::KernelUnavailable`](crate::ResizeError::KernelUnavailable)
    /// when a resize is made.
    #[must_use]
    pub fn with_kernel(mut self, kernel: Kernel) -> Self {
        self.kernel = kernel;
        self
    }

    /// Lets a resize hold at most `bytes`: the weights, the filtered rows and
    /// the pictures it makes, without the source. One that may take more is
    /// refused with
    /// [`ResizeError::MemoryLimit`](crate::ResizeError::MemoryLimit) before
    /// anything is allocated.
    #[must_use]
    pub fn with_max_memory(mut self, bytes: usize) -> Self {
        self.max_memory = bytes;
        self
    }

    /// The kernel that runs.
    #[must_use]
    pub fn kernel(&self) -> Kernel {
        self.kernel
    }

    /// The most bytes a resize may hold.
    #[must_use]
    pub fn max_memory(&self) -> usize {
        self.max_memory
    }
}

impl Default for ResizeOptions {
    fn default() -> Self {
        Self::new()
    }
}
