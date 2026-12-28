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
