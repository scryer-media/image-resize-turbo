# Unsafe code

What kinds of `unsafe` code there are, where, how many, and what checks each.

## How many

Counted in the source text, comments left out, tests and the code of every
architecture included. "Blocks" are `unsafe {` and "functions" are `unsafe fn`.
There is no `unsafe impl` in `src/`.

| Where | Blocks | Functions |
| --- | --: | --: |
| x86-64 kernels for opaque pictures (`opaque/x86.rs`) | 71 | 40 |
| x86-64 kernels for alpha (`alpha/x86.rs`) | 19 | 11 |
| AArch64 kernels for opaque pictures (`opaque/neon.rs`) | 13 | 5 |
| AArch64 kernels for alpha (`alpha/neon.rs`) | 10 | 6 |
| x86-64 kernels that add rows to sums (`down/x86.rs`) | 5 | 3 |
| AArch64 kernels that add rows to sums (`down/neon.rs`) | 2 | 1 |
| **All of `src/`** | **120** | **66** |

`examples/resize_harness/counting.rs` has 4 blocks, 4 functions and one
`unsafe impl`. It is not in the published crate.

## What kinds, and what checks each

**Vector kernels.** Intrinsics from `core::arch`. A kernel may run only on a CPU
that has its features, and loads and stores through pointers. Each checks the
lengths of its slices, and that the taps lie inside them, before it reads or
writes through a pointer.

- Unit tests give every kernel of the CPU and the portable code the same
  pictures: noise, the extremes, sides of a few pixels, enlargements and
  reductions, and compare the bytes.
- `cargo xtask ci harness` does the same on larger pictures, in a release build.
- `cargo xtask ci test-levels` runs all tests once with each kernel of the CPU
  as the one a resize picks.
- AddressSanitizer sees every load and store.

**Calls to a kernel.** Each table of passes, such as `SSE2` or `PASSES` in the
files of `opaque` and `alpha`, holds closures that call a function compiled for a CPU feature.
`Kernel::passes` in `opaque.rs` and `Kernel::alpha_passes` in `alpha.rs` give a
table out only when the CPU has the features, and the portable passes otherwise.
SSE2 and NEON are part of every CPU of their architectures.

- A test asks for every kernel, and one the CPU lacks is refused.

**A register taken as an array.** One `transmute` in `opaque/neon.rs`. The
compiler checks that the sizes are equal.

**The allocator of the harness.** `examples/resize_harness/counting.rs` counts
the heap for the harness and for `tests/memory.rs`. It passes every call on to the
system's allocator as it came.

The weights, the portable passes, the bookkeeping of the rows and everything else
is safe code.

## The lanes

| Command | What runs | What it does not see |
| --- | --- | --- |
| `cargo xtask ci miri` | small pictures through every resize with the portable passes | vector kernels |
| `cargo xtask ci asan` | all tests, on x86-64 and on AArch64 | kernels the runner's CPU lacks |

They use the nightly compiler that `xtask/src/ci.rs` names, which rustup has to
have.
