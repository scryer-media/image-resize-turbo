# Rules for contributors to image-resize-turbo

These rules apply to every change, however it is made.

## What this repository is

`image-resize-turbo` resizes pictures of 8 bits a channel with a Lanczos filter
of three lobes, in fixed point. It takes a picture whole or a row at a time.

## Layout

- `src/` is the crate. `lib.rs` lists the public interface, and `whole.rs` has
  the functions for a picture in memory. `picture.rs`, `options.rs` and
  `error.rs` hold the types they take and give.
- `src/taps.rs` makes the filter weights. `src/opaque.rs`, `src/alpha.rs` and
  `src/plane.rs` are the three resizes with their portable passes, and the
  vector passes are in the folders `src/opaque/`, `src/alpha/` and `src/down/`.
  `src/down.rs` is the pass over the height that they share.
  `src/kernel.rs` asks which of them the CPU can run.
- `src/memory.rs` works out what a resize may hold, and refuses sizes.
- `src/reference.rs` is a resize in `f64` that the tests compare with.
- `examples/resize_harness/` checks and times the kernels of a CPU.
- `xtask/` holds the repository tasks. `docs/` holds written summaries.

## Licence and provenance

The crate is `MIT OR Apache-2.0`.

- Code is written here. No code, table or structure is taken from a copyleft,
  weak-copyleft or commercially licensed implementation, and none is opened as a
  reference while writing code here. A change that cannot show where its code
  came from is not merged.
- New dependencies must be MIT, Apache-2.0, BSD, ISC, Zlib or Unicode licensed.
  Anything else is refused. The crate has none now.

## Resize rules

- **Every kernel gives the same bytes.** The portable passes are complete on
  their own and say what the result is. Vector code is selected at run time and
  checked against them on the same inputs.
- **Moving or speeding up code does not change the result.** A change that is
  meant to alter output is made separately, and says what it alters.
- A flat picture stays flat.
- The row interface gives the bytes the whole-picture functions give.
- The published crate links no C.
- A claim about speed or memory comes with a measurement on named sizes. Raw
  results stay outside the repository; summaries go in `docs/`.

## Sizes from outside

- **No allocation is sized by a caller's number without a check first.** A
  resize works out what it may hold, and compares it with
  `ResizeOptions::max_memory`, before it allocates. A buffer added to a resize is
  added to `src/memory.rs` in the same change.
- No size, stride, buffer or row makes the crate panic, hang or read out of
  bounds. One that does is a security bug, and gets a regression test.

## Unsafe code

`unsafe` is for vector kernels, which [docs/unsafe.md](docs/unsafe.md) counts.
Each `unsafe` block written or changed here carries a written safety argument. A
change that adds or removes a block updates the counts in that file.
`cargo xtask ci miri` runs in CI on every push, and `cargo xtask ci asan` every
night and on request, in its own workflow. Do not suppress a failure in one of
those lanes.

## Repository hygiene

- Commits are SSH-signed. Never pass `--no-gpg-sign`.
- Never run destructive git working-tree operations (`checkout --`,
  `restore`, `reset --hard`, `clean`, `stash`) in a shared checkout.
- Branch names use gitflow prefixes: `feature/…`, `bugfix/…`, `hotfix/…`.
- Do not push. The maintainer pushes.
- The pre-commit hook (`.githooks/pre-commit`) rejects home paths, the local
  username and secrets. Keep it enabled: `git config core.hooksPath .githooks`.
- No image is tracked. The tests make their pictures.
- `cargo xtask ci fmt clippy docs msrv test` must pass before a commit is
  proposed; `cargo xtask ci` lists every check CI runs, and CI runs them
  through the same command.
- Any change to the crate's code bumps its version, `Cargo.lock` and
  `CHANGELOG.md` in the same change, once 0.1.0 is released.
- Use `cargo nextest run --no-fail-fast` for test sweeps. Install
  `cargo-nextest` 0.9.143 as in CI. Run doctests separately with
  `cargo test --doc`.
- Keep raw benchmark data, machine-readable reports and profiling bundles
  outside the repository. Commit Markdown summaries and source identities.
