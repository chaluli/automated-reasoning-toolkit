//! Quantifier elimination and model-based projection for linear arithmetic.
//!
//! - [`virtual_substitution`]: Loos–Weispfenning substitution of a
//!   [`VirtualTerm`] (a term, a term plus an infinitesimal, or minus
//!   infinity) for a real constant.
//! - [`mbp_virtual_term`]: model-based selection of a virtual term, as in
//!   Komuravelli, Gurfinkel and Chaki, "SMT-based Model Checking for
//!   Recursive Programs" (CAV 2014).
//! - [`mbp_int_term`] and [`int_substitution`]: the same for integers, with
//!   [`IntVirtualTerm`]s `floor(t) + k` or `ceil(t) + k` chosen by a
//!   model-guided version of Cooper's method.
//! - [`qe_mbp`]: quantifier elimination by enumerating model-based
//!   projections with a [`Solver`](crate::smt::Solver).
//! - [`strategy`]: strategy improvement, which decides a formula by
//!   synthesising a winning strategy for the game it defines.
//!
//! Projection handles linear arithmetic over integers and reals together
//! (LIRA), with `floor` and `mod` by constants. Literals are made linear
//! using a model: the floor of a term is split into its integer-valued part
//! and a *floor atom*, the floor of a term over `Real` symbols, which is an
//! opaque coordinate of the linear vectors (see
//! [`dim_of_term`](crate::linalg::affine::dim_of_term)) defined by its
//! bounds `floor(u) <= u < floor(u) + 1`. A real constant under a floor
//! atom is projected by taking the atoms as parameters and then eliminating
//! them as integers. So projections, and the terms of strategies, may
//! contain floors of terms over reals.

mod integer;
mod linear;
mod qe;
pub mod strategy;
#[cfg(test)]
mod tests;
mod virtual_term;

use std::fmt;

use crate::interpretation::{Interpretation, Scalar};
use crate::linalg::affine::{sym_of_dim, term_of_dim, CONST_DIM};
use crate::linalg::QQVector;
use crate::num::QQ;
use crate::syntax::{Context, SubstError};

pub use integer::{int_substitution, mbp_int_term, IntVirtualTerm, Round};
pub use linear::Constraint;
pub use qe::{qe_mbp, QeError};
pub use virtual_term::{mbp_virtual_term, select_real_term, virtual_substitution, VirtualTerm};

/// An error from a projection ([`virtual_substitution`],
/// [`mbp_virtual_term`], [`int_substitution`] or [`mbp_int_term`]).
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ProjectionError {
    /// The symbol to eliminate is not a `Real` constant (for a real
    /// projection).
    NotReal {
        /// The symbol, as displayed.
        symbol: String,
    },
    /// The symbol to eliminate is not an `Int` constant (for an integer
    /// projection).
    NotInt {
        /// The symbol, as displayed.
        symbol: String,
    },
    /// A term that must be integer-valued (the argument of `mod`, say) has
    /// a value that is not an integer.
    Mixed,
    /// A vector has a coordinate that is not the dimension of a symbol or
    /// term of the context.
    Coordinate {
        /// The vector, in its `Debug` form.
        vector: String,
    },
    /// The symbol occurs other than in linear arithmetic atoms: under a
    /// nonlinear operator, in an `ite`, in an argument of a function
    /// symbol, or alongside a bound variable.
    Nonlinear {
        /// The symbol, as displayed.
        symbol: String,
    },
    /// A literal is not a linear arithmetic literal.
    NonlinearLiteral {
        /// The literal, as displayed.
        literal: String,
    },
    /// The virtual term mentions the symbol it replaces.
    Circular {
        /// The symbol, as displayed.
        symbol: String,
    },
    /// The model has no numeric value for a symbol that is needed.
    Unbound {
        /// The symbol (or opaque term, or bare dimension), as displayed.
        symbol: String,
    },
    /// A literal is false in the model.
    Unsatisfied,
    /// Substituting a virtual term fails: the formula uses a free variable
    /// at two types, or the term mentions an opaque term with free
    /// variables (see [`SubstError`]).
    Substitution(SubstError),
}

impl fmt::Display for ProjectionError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::NotReal { symbol } => write!(f, "{symbol} is not a real constant"),
            Self::NotInt { symbol } => write!(f, "{symbol} is not an integer constant"),
            Self::Mixed => write!(f, "an integer term has a value that is not an integer"),
            Self::Coordinate { vector } => {
                write!(f, "{vector} has a coordinate that is no symbol or term")
            }
            Self::Nonlinear { symbol } => {
                write!(f, "{symbol} occurs outside a linear arithmetic atom")
            }
            Self::NonlinearLiteral { literal } => {
                write!(f, "{literal} is not a linear arithmetic literal")
            }
            Self::Circular { symbol } => write!(f, "virtual term for {symbol} mentions {symbol}"),
            Self::Unbound { symbol } => write!(f, "no numeric value for {symbol}"),
            Self::Unsatisfied => write!(f, "a literal is false in the model"),
            Self::Substitution(e) => write!(f, "substituting a virtual term failed: {e}"),
        }
    }
}

impl std::error::Error for ProjectionError {}

/// The value of the affine vector `v` in `model`.
///
/// # Errors
///
/// Returns [`ProjectionError::Unbound`] if `model` has no numeric value for
/// a coordinate of `v`.
pub(super) fn value<'id>(
    ctx: &Context<'id>,
    model: &Interpretation<'id>,
    v: &QQVector,
) -> Result<QQ, ProjectionError> {
    let mut sum = QQ::zero();
    for (dim, coeff) in v.iter() {
        if dim == CONST_DIM {
            sum += coeff;
            continue;
        }
        if let Some(t) = term_of_dim(ctx, dim) {
            let q = model
                .evaluate_term(ctx, &[], t)
                .map_err(|_| ProjectionError::Unbound {
                    symbol: ctx.display(t).to_string(),
                })?;
            sum += &(coeff * &q);
            continue;
        }
        let sym = sym_of_dim(ctx, dim);
        match sym.and_then(|s| model.constant(ctx, s)) {
            Some(Scalar::Real(q)) => sum += &(coeff * &q),
            _ => {
                return Err(ProjectionError::Unbound {
                    symbol: sym.map_or_else(|| dim.to_string(), |s| ctx.show_symbol(s).to_string()),
                })
            }
        }
    }
    Ok(sum)
}
