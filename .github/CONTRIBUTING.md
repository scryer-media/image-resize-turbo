# Contributing

Thanks for looking. A few things before you open a pull request:

- Read [AGENTS.md](../AGENTS.md).
- Code is your own. Never from a copyleft, weak-copyleft or commercially
  licensed implementation. By contributing you license your work as
  `MIT OR Apache-2.0`.
- Run the checks listed under "Repository hygiene" in
  [AGENTS.md](../AGENTS.md) locally. The build needs Rust and nothing else.
- Enable the hooks once per clone: `git config core.hooksPath .githooks`.

Install the test runner with `cargo install cargo-nextest --locked --version 0.9.143`.
Nextest runs unit and integration tests; Cargo runs doctests.
