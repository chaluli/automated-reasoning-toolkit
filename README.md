# automated-reasoning-toolkit
A Rust SDK for (symbolic) automated reasoning techniques and a common interface to several solver backends

## Cargo features

| Feature | Enables |
| --- | --- |
| `num-backend` (default) | Arbitrary-precision numbers from the `num` crates. |
| `gmp` | Arbitrary-precision numbers from GMP (via `rug`), instead of `num`. |
| `z3` | The Z3 SMT solver (`smt::z3`). The build downloads a prebuilt static Z3 from its GitHub releases; the version is set by `Z3_SYS_Z3_VERSION` in `.cargo/config.toml`. |
| `cvc5` | The cvc5 SMT solver (`smt::cvc5`), linked statically from a prebuilt release. Run `scripts/fetch-cvc5.sh` once first; it installs cvc5 in `.solvers/`, where `.cargo/config.toml` points the build. |
| `cvc5-parser` | `cvc5`, with cvc5's own SMT-LIB parser linked too. Only tests use it: they check that cvc5 reads this crate's printed SMT-LIB and agrees on its meaning. |

For example, `cargo test --features "z3 cvc5"` tests both solvers, including
checks that they agree.

## Continuous integration

Every pull request runs `cargo fmt`, clippy and the tests on each feature
set (on Linux, and on macOS with the default and all features), rustdoc,
a check of the minimum Rust version, `cargo deny`, and a coverage report
(in the run's summary). Each night, the property tests run with 1024 cases
and a new seed, and the dependencies are checked against security
advisories; a failure opens an issue.

Dependencies are permissively licensed, except behind opt-in features:
`gmp` uses the LGPL crates `rug` and `gmp-mpfr-sys`, and `cvc5` links the
LGPL GMP library that the prebuilt cvc5 bundles. CI checks that the other
features bring in nothing copyleft.
