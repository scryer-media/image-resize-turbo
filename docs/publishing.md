# Publishing

Releases are published by `.github/workflows/release.yml`, for a signed tag
`v<version>` on a commit of `main` that passed CI. `cargo xtask release`
(`xtask/src/release.rs`, plain Rust with no dependencies) checks the release on
the releaser's machine, creates the tag and pushes it, which starts the
workflow.

## One-time setup, before the first release

1. **Publish the first version from a machine with a crates.io token.**
   crates.io only lets a workflow publish a crate that already exists, so the
   first release is cut with

   ```sh
   cargo xtask release --publish
   ```

   which runs the checks, creates the signed tag, runs `cargo publish` and
   then pushes the tag. The workflow sees the version on crates.io, skips its
   own upload and creates the GitHub release.
2. **Turn on trusted publishing** at
   `https://crates.io/crates/image-resize-turbo/settings/new-trusted-publisher`:
   repository owner `scryer-media`, repository `image-resize-turbo`,
   workflow `release.yml`, environment `crates-io`.
3. **Create the `crates-io` environment** in the GitHub repository settings.
   If it is restricted to refs, allow both the tags `v*` and the branch `main`,
   from which a stopped release is picked up. No secrets are needed, the
   workflow gets a short-lived token from crates.io through OIDC.

Tags are signed with a key that GitHub knows as a signing key of the
releaser's account. The workflow refuses a tag that GitHub does not verify.

The release workflow needs `contents: write` to create the GitHub release,
which it requests for that job only.

## Each release

1. On `main`:
   - set `version` in `Cargo.toml` and refresh `Cargo.lock`;
   - give `CHANGELOG.md` a `## <version>` heading. It is the version alone,
     without a date and not marked unreleased;
   - commit, signed, and push. Wait for `ci` to go green on that commit.
2. Actions → `release` → Run workflow, branch `main`, the version, and
   `dry_run` left on. The run needs no tag yet. It refuses a version that is
   not the manifest's, a changelog without that heading, a commit that is not
   on `main` or whose `ci-complete` is not green, a tag `v<version>` that is
   not signed or is at another commit, a public API change larger than the
   version bump (`cargo semver-checks`, from the second release on), and a
   crate that does not package.
3. `cargo xtask release --dry-run`, then `cargo xtask release`. The dry run
   works on any branch and on a dirty tree, and lists everything a real run
   would refuse rather than stopping at the first. A real run refuses a dirty
   tree, an unsigned HEAD, a branch other than `main`, a changelog without the
   heading, a README that shows neither the version nor its major.minor, and a
   tag that is at another commit. It then runs the tests in release mode
   (`--skip-tests` leaves them to CI) and a `cargo publish --dry-run`, creates
   the signed tag `v<version>` and pushes it.

The workflow then makes the checks of step 2 again, now with the tag, publishes
to crates.io and creates the GitHub release with the changelog section as its
notes.

A run that fails can be repeated: a version already on crates.io and a release
that already exists are taken as done. It can also be started again from the
Actions tab with `dry_run` off, which needs the tag.
