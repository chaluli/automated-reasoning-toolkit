//! Automated reasoning over arithmetic formulas.
//!
//! The crate is organised in layers:
//!
//! - [`syntax`]: terms and formulas (linear and nonlinear arithmetic over
//!   `Int` and `Real`, arrays, uninterpreted functions, quantifiers),
//!   hash-consed in a [`Context`](syntax::Context), with traversal,
//!   substitution, printing and [transformations](syntax::transform) such as
//!   prenex form, miniscoping and simplification.
//! - [`interpretation`]: models, which evaluate expressions and select
//!   implicants.
//! - [`smt`]: the [`Solver`](smt::Solver) interface, an incremental solver
//!   over pluggable [`Backend`](smt::Backend)s (Z3 and cvc5, behind cargo
//!   features), solver-based simplification, and an SMT-LIB
//!   [parser](smt::parser) and [printer](smt::printer).
//! - [`quantifier`]: model-based projection and quantifier elimination for
//!   linear integer and real arithmetic, and [strategy
//!   improvement](quantifier::strategy), which decides quantified formulas
//!   by synthesising winning strategies.
//! - [`linalg`], [`num`] and [`algebra`]: the vectors, matrices, exact
//!   rationals and algebraic traits the rest is built on.
//!
//! # Cargo features
//!
//! - `num-backend` (default): arbitrary-precision arithmetic from the `num`
//!   crates; `gmp` uses GMP (through `rug`) instead.
//! - `z3`: the Z3 backend, `smt::z3`. The build downloads a prebuilt Z3.
//! - `cvc5`: the cvc5 backend, `smt::cvc5`, linked from a prebuilt
//!   release that `scripts/fetch-cvc5.sh` installs.
//!
//! # Building formulas
//!
//! Every expression lives in a [`Context`](syntax::Context), which
//! [`Context::scope`](syntax::Context::scope) creates for the duration of a
//! closure; its handles cannot escape the closure or mix with another
//! context's. Bound variables are de Bruijn indices.
//!
//! ```
//! use automated_reasoning_toolkit::syntax::{Context, Expr, Typ, TypFo};
//!
//! let shown = Context::scope(|mut ctx| {
//!     // The constant `y`, and `exists x. y < x`.
//!     let y = ctx.mk_symbol("y", Typ::Real);
//!     let Ok(Expr::ArithTerm(y)) = ctx.mk_const(y) else { unreachable!() };
//!     let Expr::ArithTerm(x) = ctx.mk_var(0, TypFo::Real) else { unreachable!() };
//!     let body = ctx.mk_lt(y, x);
//!     let phi = ctx.mk_exists("x", TypFo::Real, body).unwrap();
//!     ctx.display(phi).to_string()
//! });
//! assert_eq!(shown, "(exists x : real. (y < x))");
//! ```
//!
//! # Eliminating quantifiers and deciding formulas
//!
//! With a solver (here Z3), [`qe_mbp`](quantifier::qe_mbp) eliminates the
//! quantifiers of a closed formula, and
//! [`simsat`](quantifier::strategy::simsat) decides its satisfiability by
//! strategy improvement.
//!
//! ```
//! # #[cfg(feature = "z3")]
//! # {
//! use automated_reasoning_toolkit::quantifier::{qe_mbp, strategy::simsat};
//! use automated_reasoning_toolkit::smt::{z3::Z3, SatResult, SmtSolver};
//! use automated_reasoning_toolkit::syntax::{Context, Expr, Typ, TypFo};
//!
//! Context::scope(|mut ctx| {
//!     let mut solver = SmtSolver::with_backend(Z3::default());
//!     // `exists x. y < x && x < z`, which is `y < z`.
//!     let consts = ["y", "z"].map(|name| {
//!         let s = ctx.mk_symbol(name, Typ::Real);
//!         let Ok(Expr::ArithTerm(t)) = ctx.mk_const(s) else { unreachable!() };
//!         t
//!     });
//!     let [y, z] = consts;
//!     let Expr::ArithTerm(x) = ctx.mk_var(0, TypFo::Real) else { unreachable!() };
//!     let (above, below) = (ctx.mk_lt(y, x), ctx.mk_lt(x, z));
//!     let body = ctx.mk_and(&[above, below]);
//!     let phi = ctx.mk_exists("x", TypFo::Real, body).unwrap();
//!     let psi = qe_mbp(&mut ctx, &mut solver, phi).unwrap();
//!     println!("{}", ctx.display(psi)); // equivalent to `y < z`
//!
//!     // `forall y. exists x. y < x` holds.
//!     let Expr::ArithTerm(y) = ctx.mk_var(1, TypFo::Real) else { unreachable!() };
//!     let above = ctx.mk_lt(y, x);
//!     let inner = ctx.mk_exists("x", TypFo::Real, above).unwrap();
//!     let unbounded = ctx.mk_forall("y", TypFo::Real, inner).unwrap();
//!     assert_eq!(simsat(&mut ctx, &mut solver, unbounded).unwrap(), SatResult::Sat);
//! });
//! # }
//! ```

pub mod algebra;
pub mod interpretation;
pub mod linalg;
pub mod num;
pub mod quantifier;
pub mod smt;
mod stack;
pub mod syntax;
