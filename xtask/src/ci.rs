//! `cargo xtask ci`: the checks `.github/workflows/ci.yml` runs. The workflow
//! runs them through this task, so what passes here is what passes there.

use std::{
    env,
    ffi::OsString,
    iter,
    path::{Path, PathBuf},
    process::{Command, ExitCode},
};

use crate::cmd::{capture, repo_root};

const USAGE: &str = "\
cargo xtask ci <check>...

  fmt     formatting of every crate
  clippy  lints of the crate, its example and its tasks
  docs    the crate's documentation, without warnings
  msrv    everything compiles with the oldest Rust the crate names, which has
          to be installed
  doctests
          the examples in the crate's documentation and README alone
  test    tests of the crate
  test-levels
          the same tests once for each kernel this CPU can run
  harness checks every kernel this CPU can run against the portable one, on
          larger pictures and built for release
  android compiles the crate for Android, on 64-bit and 32-bit Arm and on
          x86-64, for which those targets have to be installed
  ios     compiles the crate for iOS and for its simulators, the same way
  miri    runs tests of the portable code in Miri, for which the nightly
          compiler has to be installed
  asan    runs the tests with AddressSanitizer, with the same compiler";

/// One command, with the variable it runs under when it needs one.
struct Step {
    variable: Option<(&'static str, &'static str)>,
    args: &'static [&'static str],
}

const fn step(args: &'static [&'static str]) -> Step {
    Step {
        variable: None,
        args,
    }
}

const FMT: &[Step] = &[step(&["fmt", "--all", "--check"])];

const CLIPPY: &[Step] = &[step(&[
    "clippy",
    "--locked",
    "--workspace",
    "--all-targets",
    "--",
    "-D",
    "warnings",
])];

const DOCS: &[Step] = &[Step {
    variable: Some(("RUSTDOCFLAGS", "-D warnings")),
    args: &["doc", "--locked", "--no-deps", "-p", "image-resize-turbo"],
}];

const TEST: &[Step] = &[
    step(&[
        "nextest",
        "run",
        "--locked",
        "-p",
        "image-resize-turbo",
        "--no-fail-fast",
    ]),
    step(&[
        "test",
        "--doc",
        "--locked",
        "-p",
        "image-resize-turbo",
        "--no-fail-fast",
    ]),
];

const HARNESS: &[Step] = &[step(&[
    "run",
    "--release",
    "--locked",
    "--quiet",
    "--example",
    "resize_harness",
    "--",
    "--check",
])];

/// The variable that holds the crate to a kernel, by a name in
/// `src/kernel.rs`, and what has the crate read it.
const LEVEL_VARIABLE: &str = "IMAGE_RESIZE_TURBO_CPU_LEVEL";
const LEVEL_CFG: (&str, &str) = ("RUSTFLAGS", "--cfg image_resize_turbo_cpu_level");

const TEST_AT_LEVEL: &[&str] = &[
    "nextest",
    "run",
    "--locked",
    "-p",
    "image-resize-turbo",
    "--no-fail-fast",
];

/// What Miri runs: small pictures, all of them with the portable code. The rest
/// is left to AddressSanitizer.
const MIRI: &[&str] = &[
    "miri",
    "test",
    "--locked",
    "-p",
    "image-resize-turbo",
    "--test",
    "portable",
];

/// The compiler for Miri and the sanitizer. The workflows name it too.
const NIGHTLY: &str = "nightly-2026-11-23";

const ASAN: &[&str] = &[
    "nextest",
    "run",
    "--locked",
    "-p",
    "image-resize-turbo",
    "--no-fail-fast",
    "--target",
];

pub fn ci(args: impl Iterator<Item = String>) -> ExitCode {
    env::set_current_dir(repo_root()).expect("enter the repository root");
    let checks: Vec<String> = args.collect();
    if checks.is_empty() {
        eprintln!("{USAGE}");
        return ExitCode::from(2);
    }
    if checks
        .iter()
        .any(|check| check == "-h" || check == "--help")
    {
        println!("{USAGE}");
        return ExitCode::SUCCESS;
    }
    let mut failed = Vec::new();
    for check in &checks {
        let passed = match check.as_str() {
            "fmt" => all(FMT),
            "clippy" => all(CLIPPY),
            "docs" => all(DOCS),
            "msrv" => msrv(),
            "android" => compiles_for(ANDROID),
            "ios" => compiles_for(IOS),
            "test" => all(TEST),
            "doctests" => all(&TEST[1..]),
            "test-levels" => test_levels(),
            "harness" => all(HARNESS),
            "miri" => miri(),
            "asan" => asan(),
            other => {
                eprintln!("ci: unknown check '{other}'\n\n{USAGE}");
                return ExitCode::from(2);
            }
        };
        if !passed {
            failed.push(check.as_str());
        }
    }
    if failed.is_empty() {
        ExitCode::SUCCESS
    } else {
        eprintln!("ci: failed: {}", failed.join(", "));
        ExitCode::FAILURE
    }
}

/// The Android targets a phone, a tablet or an emulator runs.
const ANDROID: &[&str] = &[
    "aarch64-linux-android",
    "armv7-linux-androideabi",
    "x86_64-linux-android",
];

/// The iOS targets: a device, and the simulators of both kinds of Mac.
const IOS: &[&str] = &[
    "aarch64-apple-ios",
    "aarch64-apple-ios-sim",
    "x86_64-apple-ios",
];

/// Compiles the library for each of `targets`, also after one failed. Nothing
/// is linked, so this needs the targets of the compiler and no more, unless
/// the build assembles code for them.
fn compiles_for(targets: &[&str]) -> bool {
    let cargo = env::var("CARGO").unwrap_or_else(|_| "cargo".into());
    let mut passed = true;
    for target in targets {
        let args = ["check", "--locked", "--lib", "--target", target];
        passed &= run(Command::new(&cargo).args(args), &args);
    }
    passed
}

/// Runs every step, also after one failed, and says whether all passed.
fn all(steps: &[Step]) -> bool {
    let cargo = env::var("CARGO").unwrap_or_else(|_| "cargo".into());
    let mut passed = true;
    for step in steps {
        let mut command = Command::new(&cargo);
        command.args(step.args);
        if let Some((name, value)) = step.variable {
            println!("ci: {name}='{value}'");
            command.env(name, value);
        }
        passed &= run(&mut command, step.args);
    }
    passed
}

/// The kernels of the crate, from the oldest to the newest, and whether this
/// CPU can run each. Build this program for x86-64 to test those of
/// x86-64: the crate is built for the same target.
fn cpu_levels() -> Vec<(&'static str, bool)> {
    let mut levels = vec![("portable", true)];
    #[cfg(target_arch = "x86_64")]
    {
        use std::arch::is_x86_feature_detected as has;
        let ssse3 = has!("ssse3");
        let avx2 = ssse3 && has!("avx2");
        let avx512 = avx2 && has!("avx512f") && has!("avx512bw") && has!("avx512vl");
        levels.extend([
            ("sse2", true),
            ("ssse3", ssse3),
            ("avx2", avx2),
            ("avx-vnni", avx2 && has!("avxvnni")),
            ("avx512", avx512),
        ]);
    }
    #[cfg(target_arch = "aarch64")]
    levels.push(("neon", true));
    levels
}

/// Runs the tests once for each level, and says at the end which ones ran.
fn test_levels() -> bool {
    let cargo = env::var("CARGO").unwrap_or_else(|_| "cargo".into());
    let mut args = TEST_AT_LEVEL.to_vec();
    if cfg!(all(target_arch = "x86_64", target_os = "macos")) {
        // On an Apple silicon Mac this program can run under Rosetta, where
        // cargo would build for AArch64.
        args.extend(["--target", "x86_64-apple-darwin"]);
    }
    let mut results = Vec::new();
    for (level, present) in cpu_levels() {
        if !present {
            results.push(format!("{level}: not run, this CPU has none"));
            continue;
        }
        println!("ci: {LEVEL_VARIABLE}='{level}'");
        let mut command = Command::new(&cargo);
        command
            .args(&args)
            .env(LEVEL_CFG.0, LEVEL_CFG.1)
            .env(LEVEL_VARIABLE, level);
        let passed = run(&mut command, &args);
        let result = if passed { "passed" } else { "failed" };
        results.push(format!("{level}: {result}"));
    }
    println!("ci: test-levels: {}", results.join("; "));
    !results.iter().any(|result| result.ends_with("failed"))
}

/// The oldest compiler the crate says it builds with.
fn minimum() -> String {
    let file = include_str!("../../Cargo.toml");
    let version = file
        .lines()
        .find_map(|line| line.strip_prefix("rust-version = "))
        .expect("a rust-version in Cargo.toml");
    version.trim_matches('"').to_owned()
}

/// The programs of one toolchain. Its folder goes in front of the others on
/// `PATH`, as `RUSTUP_TOOLCHAIN` alone is only followed by the programs that
/// rustup has put there: a `cargo` from elsewhere takes no notice of it, and
/// `cargo miri` is not found where rustup has made no link to it.
struct Toolchain {
    name: String,
    path: OsString,
    cargo: PathBuf,
}

impl Toolchain {
    /// Finds it, or says what is missing.
    fn find(name: String) -> Option<Self> {
        let which = ["which", "--toolchain", &name, "cargo"];
        let Some(cargo) = capture("rustup", &which) else {
            eprintln!("ci: rustup has no toolchain '{name}' with a cargo");
            return None;
        };
        let cargo = PathBuf::from(cargo);
        let folder = cargo.parent()?.to_path_buf();
        let others = env::var_os("PATH").unwrap_or_default();
        let path = env::join_paths(iter::once(folder).chain(env::split_paths(&others))).ok()?;
        Some(Self { name, path, cargo })
    }

    fn cargo(&self) -> Command {
        println!("ci: with {}", self.name);
        self.with(Command::new(&self.cargo))
    }

    fn with(&self, mut command: Command) -> Command {
        command
            .env("PATH", &self.path)
            .env("RUSTUP_TOOLCHAIN", &self.name);
        command
    }

    /// The target it builds for when none is named.
    fn host(&self) -> Option<String> {
        let rustc = self.cargo.with_file_name("rustc");
        let output = self.with(Command::new(rustc)).arg("-vV").output().ok()?;
        let version = String::from_utf8(output.stdout).ok()?;
        let host = version
            .lines()
            .find_map(|line| line.strip_prefix("host: "))?;
        Some(host.to_owned())
    }
}

/// Compiles everything with the oldest compiler.
fn msrv() -> bool {
    let args = ["check", "--locked", "--workspace", "--all-targets"];
    let Some(toolchain) = Toolchain::find(minimum()) else {
        return false;
    };
    run(toolchain.cargo().args(args), &args)
}

/// Runs a few tests in Miri.
fn miri() -> bool {
    let Some(toolchain) = Toolchain::find(NIGHTLY.to_owned()) else {
        return false;
    };
    run(toolchain.cargo().args(MIRI), MIRI)
}

/// Runs the tests with AddressSanitizer. A target has to be named, or build
/// scripts and procedural macros would be built with it too.
fn asan() -> bool {
    let Some(toolchain) = Toolchain::find(NIGHTLY.to_owned()) else {
        return false;
    };
    let Some(host) = toolchain.host() else {
        eprintln!("ci: asan: rustc does not say what it builds for");
        return false;
    };
    let args = [ASAN, &[&host]].concat();
    let mut command = toolchain.cargo();
    command.args(&args).env("RUSTFLAGS", "-Zsanitizer=address");
    run(&mut command, &args)
}

fn run(command: &mut Command, args: &[&str]) -> bool {
    let program = Path::new(command.get_program()).file_stem();
    let program = program.unwrap_or_default().display();
    println!("ci: {program} {}", args.join(" "));
    command.status().is_ok_and(|status| status.success())
}
