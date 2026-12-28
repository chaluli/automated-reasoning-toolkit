//! SMT solvers: a common interface, and backends for Z3 and cvc5.
//!
//! [`Solver`] is the interface the rest of the library programs against: an
//! incremental solver for closed formulas, with assumptions, models (as
//! [`Interpretation`]s) and unsat cores. [`SmtSolver`] implements it for any
//! [`Backend`], which supplies only primitive term construction, solving and
//! value inspection; the translation (Int/Real coercions, binders, division
//! by zero, assumptions, reading models back) is shared, so every backend
//! gives formulas the same meaning.
//!
//! Backends are behind cargo features: `z3` (`z3::Z3Solver`) and `cvc5`
//! (`cvc5::Cvc5Solver`).
//!
//! SMT-LIB text is read by [`parser`] and written by [`printer`], as
//! [`Script`]s of [`Command`]s or as single terms.
//!
//! # Semantics
//!
//! Formulas are interpreted as in SMT-LIB. Division by zero is total but
//! unspecified: `a / 0` and `mod(a, 0)` are functions of `a` that the solver
//! may choose, and a model records its choice (see
//! [`Interpretation::set_div_by_zero`]), so evaluating a formula in a model
//! of it gives true.

mod backend;
mod decode;
mod encode;
pub mod parser;
pub mod printer;
mod script;
pub mod simplify;
mod solver;

#[cfg(feature = "cvc5")]
pub mod cvc5;
#[cfg(feature = "z3")]
pub mod z3;

#[cfg(all(test, any(feature = "z3", feature = "cvc5")))]
mod tests;

use std::fmt;

pub use backend::{ArrayView, Backend, Op, View};
pub use script::{Command, Script};
pub use solver::SmtSolver;

use crate::interpretation::{Interpretation, ValueError};
use crate::syntax::{Context, Formula};

/// The answer to a satisfiability query.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum SatResult {
    /// Satisfiable: there is a model.
    Sat,
    /// Unsatisfiable: there is no model.
    Unsat,
    /// The solver gave up; see [`Solver::reason_unknown`].
    Unknown,
}

/// The answer to a validity query, such as [`entails`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Validity {
    /// Valid: true in every model.
    Valid,
    /// Not valid: some model is a counterexample.
    Invalid,
    /// The solver gave up; see [`Solver::reason_unknown`].
    Unknown,
}

/// A satisfiability answer with a model when satisfiable.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Outcome<'id> {
    /// Satisfiable, with a model.
    Sat(Interpretation<'id>),
    /// Unsatisfiable.
    Unsat,
    /// The solver gave up; see [`Solver::reason_unknown`].
    Unknown,
}

/// An error from a [`Solver`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Error {
    /// A formula given to the solver has free variables.
    NotClosed,
    /// A model was requested, but the last check did not answer `Sat` (or
    /// the solver changed since).
    NoModel,
    /// An unsat core was requested, but the last check did not answer
    /// `Unsat` (or the solver changed since).
    NoCore,
    /// More scopes were popped than pushed.
    Pop {
        /// The number of scopes to pop.
        requested: u32,
        /// The number of open scopes.
        depth: u32,
    },
    /// Something the backend cannot express in our syntax, or vice versa:
    /// for example, an irrational value in a model.
    Unsupported(String),
    /// A value in a model does not fit its symbol.
    Value(ValueError),
    /// The backend reported an error.
    Backend(String),
}

impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::NotClosed => write!(f, "formula has free variables"),
            Self::NoModel => write!(f, "no model: the last check was not satisfiable"),
            Self::NoCore => write!(f, "no unsat core: the last check was not unsatisfiable"),
            Self::Pop { requested, depth } => {
                write!(f, "cannot pop {requested} scopes from depth {depth}")
            }
            Self::Unsupported(what) => write!(f, "unsupported: {what}"),
            Self::Value(e) => write!(f, "{e}"),
            Self::Backend(msg) => write!(f, "solver error: {msg}"),
        }
    }
}

impl std::error::Error for Error {}

impl From<ValueError> for Error {
    fn from(e: ValueError) -> Self {
        Self::Value(e)
    }
}

/// An incremental SMT solver for closed formulas over a [`Context`].
///
/// The solver holds a stack of scopes of asserted formulas. A check
/// decides the conjunction of the asserted formulas and the check's
/// assumptions. After a `Sat` answer, [`Solver::model`] gives a model;
/// after `Unsat`, [`Solver::unsat_core`] gives assumptions that suffice for
/// unsatisfiability. Any change to the solver (asserting, pushing, popping,
/// resetting, checking again) discards the model and core.
pub trait Solver<'id> {
    /// Assert `formulas` in the current scope. They must be closed.
    ///
    /// # Errors
    ///
    /// Returns [`Error::NotClosed`] if a formula has free variables (and
    /// then asserts none of them). An implementation also returns an error
    /// if it cannot translate a formula ([`Error::Unsupported`]) or the
    /// backend fails ([`Error::Backend`]).
    fn add(&mut self, ctx: &Context<'id>, formulas: &[Formula<'id>]) -> Result<(), Error>;

    /// Open a scope.
    ///
    /// # Errors
    ///
    /// Returns [`Error::Backend`] if the backend fails.
    fn push(&mut self) -> Result<(), Error>;

    /// Close the `n` innermost scopes, retracting what was asserted in them.
    ///
    /// # Errors
    ///
    /// Returns [`Error::Pop`] if fewer than `n` scopes are open (and then
    /// changes nothing), or [`Error::Backend`] if the backend fails.
    fn pop(&mut self, n: u32) -> Result<(), Error>;

    /// Retract everything and close all scopes.
    ///
    /// # Errors
    ///
    /// Returns [`Error::Backend`] if the backend fails.
    fn reset(&mut self) -> Result<(), Error>;

    /// Decide the asserted formulas together with `assumptions`, which must
    /// be closed. Assumptions hold for this check only.
    ///
    /// # Errors
    ///
    /// Returns [`Error::NotClosed`] if an assumption has free variables.
    /// An implementation also returns an error if it cannot translate an
    /// assumption ([`Error::Unsupported`]) or the backend fails
    /// ([`Error::Backend`]). A solver that gives up answers
    /// [`SatResult::Unknown`] rather than failing.
    fn check(
        &mut self,
        ctx: &Context<'id>,
        assumptions: &[Formula<'id>],
    ) -> Result<SatResult, Error>;

    /// A model of the asserted formulas and assumptions of the last check,
    /// which must have answered `Sat`. It gives a value to every constant
    /// (arrays included) and function symbol the solver has seen, other
    /// than functions that take or return arrays, and the values of
    /// division by zero.
    /// It is complete (see [`Interpretation`]): symbols the solver has not
    /// seen, which nothing constrains, have their type's default.
    ///
    /// # Errors
    ///
    /// Returns [`Error::NoModel`] if the last check did not answer `Sat` or
    /// the solver changed since. An implementation also returns an error if
    /// a value has no counterpart in our syntax ([`Error::Unsupported`]),
    /// does not fit its symbol ([`Error::Value`]), or the backend fails
    /// ([`Error::Backend`]).
    fn model(&mut self, ctx: &mut Context<'id>) -> Result<Interpretation<'id>, Error>;

    /// Assumptions of the last check, which must have answered `Unsat`,
    /// that are unsatisfiable together with the asserted formulas.
    ///
    /// # Errors
    ///
    /// Returns [`Error::NoCore`] if the last check did not answer `Unsat`
    /// or the solver changed since, or [`Error::Backend`] if the backend
    /// fails.
    fn unsat_core(&mut self) -> Result<Vec<Formula<'id>>, Error>;

    /// Why the last check answered `Unknown`, if the solver says.
    fn reason_unknown(&mut self) -> Option<String>;
}

impl<'id, T: Solver<'id> + ?Sized> Solver<'id> for &mut T {
    fn add(&mut self, ctx: &Context<'id>, formulas: &[Formula<'id>]) -> Result<(), Error> {
        (**self).add(ctx, formulas)
    }

    fn push(&mut self) -> Result<(), Error> {
        (**self).push()
    }

    fn pop(&mut self, n: u32) -> Result<(), Error> {
        (**self).pop(n)
    }

    fn reset(&mut self) -> Result<(), Error> {
        (**self).reset()
    }

    fn check(
        &mut self,
        ctx: &Context<'id>,
        assumptions: &[Formula<'id>],
    ) -> Result<SatResult, Error> {
        (**self).check(ctx, assumptions)
    }

    fn model(&mut self, ctx: &mut Context<'id>) -> Result<Interpretation<'id>, Error> {
        (**self).model(ctx)
    }

    fn unsat_core(&mut self) -> Result<Vec<Formula<'id>>, Error> {
        (**self).unsat_core()
    }

    fn reason_unknown(&mut self) -> Option<String> {
        (**self).reason_unknown()
    }
}

/// Decide `formula` together with the solver's assertions, which are left
/// unchanged.
///
/// # Errors
///
/// Returns the error of [`Solver::check`], such as [`Error::NotClosed`] if
/// `formula` has free variables.
pub fn is_sat<'id>(
    solver: &mut impl Solver<'id>,
    ctx: &Context<'id>,
    formula: Formula<'id>,
) -> Result<SatResult, Error> {
    solver.check(ctx, &[formula])
}

/// Decide `formula` together with the solver's assertions, which are left
/// unchanged, with a model if satisfiable.
///
/// # Errors
///
/// Returns the error of [`Solver::check`], such as [`Error::NotClosed`] if
/// `formula` has free variables, or of [`Solver::model`].
pub fn get_model<'id>(
    solver: &mut impl Solver<'id>,
    ctx: &mut Context<'id>,
    formula: Formula<'id>,
) -> Result<Outcome<'id>, Error> {
    Ok(match solver.check(ctx, &[formula])? {
        SatResult::Sat => Outcome::Sat(solver.model(ctx)?),
        SatResult::Unsat => Outcome::Unsat,
        SatResult::Unknown => Outcome::Unknown,
    })
}

/// Does `premise` entail `conclusion`, given the solver's assertions?
/// The assertions are left unchanged.
///
/// # Errors
///
/// Returns the error of [`Solver::check`], such as [`Error::NotClosed`] if
/// `premise` or `conclusion` has free variables.
pub fn entails<'id>(
    solver: &mut impl Solver<'id>,
    ctx: &mut Context<'id>,
    premise: Formula<'id>,
    conclusion: Formula<'id>,
) -> Result<Validity, Error> {
    let counterexample = ctx.mk_not(conclusion);
    Ok(match solver.check(ctx, &[premise, counterexample])? {
        SatResult::Sat => Validity::Invalid,
        SatResult::Unsat => Validity::Valid,
        SatResult::Unknown => Validity::Unknown,
    })
}

/// Are `a` and `b` equivalent, given the solver's assertions? The
/// assertions are left unchanged.
///
/// # Errors
///
/// Returns the error of [`Solver::check`], such as [`Error::NotClosed`] if
/// `a` or `b` has free variables.
pub fn equiv<'id>(
    solver: &mut impl Solver<'id>,
    ctx: &mut Context<'id>,
    a: Formula<'id>,
    b: Formula<'id>,
) -> Result<Validity, Error> {
    let same = ctx.mk_iff(a, b);
    let t = ctx.mk_true();
    entails(solver, ctx, t, same)
}
