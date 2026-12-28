//! Projection of integer constants: a model-guided version of Cooper's
//! method, as in SRK's `select_int_term`, extended to bounds that are not
//! integer-valued.
//!
//! The bound `a*x + t <= 0` on an integer `x` (with `a > 0`) is met by
//! `floor(-t/a)`, and eliminating `x` can leave divisibility conditions
//! behind, so virtual terms have the form `floor(t) + k` or `ceil(t) + k`.
//! A model picks one: the bound closest to `x`'s value, shifted by an offset
//! that keeps it congruent to `x` modulo the divisors in the literals, so
//! every literal still holds when it replaces `x`.

use super::linear::{denominators, floor_of, integer, integral, linearize_literal, Constraint};
use super::{value, ProjectionError};
use crate::interpretation::Interpretation;
use crate::linalg::affine::{dim_of_sym, of_linterm, CONST_DIM};
use crate::linalg::{Dim, QQVector};
use crate::num::{Rounding, QQ, ZZ};
use crate::syntax::{
    substitute_map, ArithCmp, ArithTerm, Context, Expr, Formula, Symbol, SymbolMap, Typ, TypArith,
};

/// How an [`IntVirtualTerm`] rounds its term to an integer.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Round {
    /// Round down: `floor(t)`.
    Floor,
    /// Round up: `ceil(t)`.
    Ceiling,
}

impl Round {
    fn apply(self, q: &QQ) -> ZZ {
        match self {
            Self::Floor => q.floor(),
            Self::Ceiling => -(-q).floor(),
        }
    }
}

/// An integer virtual term `round(term) + offset`: `term` is an affine
/// vector (see [`crate::linalg::affine`]) with rational coefficients, over
/// symbols of any numeric type (and opaque terms), and `round` is `floor`
/// or `ceil`.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct IntVirtualTerm {
    term: QQVector,
    round: Round,
    offset: ZZ,
}

impl IntVirtualTerm {
    /// `round(term) + offset`.
    #[must_use]
    pub fn new(term: QQVector, round: Round, offset: ZZ) -> Self {
        Self {
            term,
            round,
            offset,
        }
    }

    /// The integer `k`.
    #[must_use]
    pub fn constant(k: ZZ) -> Self {
        Self::new(QQVector::zero(), Round::Floor, k)
    }

    /// The affine vector `term` that is rounded.
    #[must_use]
    pub fn term(&self) -> &QQVector {
        &self.term
    }

    /// How `term` is rounded.
    #[must_use]
    pub fn round(&self) -> Round {
        self.round
    }

    /// The integer `offset` added after rounding.
    #[must_use]
    pub fn offset(&self) -> &ZZ {
        &self.offset
    }

    /// This virtual term as an `Int` term of `ctx`, without rounding if
    /// `term` is integer-valued (integer coefficients over `Int` symbols
    /// and terms). `None` if some dimension of `term` is not a symbol or
    /// term of `ctx`.
    pub fn to_term<'id>(&self, ctx: &mut Context<'id>) -> Option<ArithTerm<'id>> {
        let t = of_linterm(ctx, &self.term)?;
        let rounded = if integral(ctx, &self.term) && ctx.arith_term_typ(t) == TypArith::Int {
            t
        } else {
            match self.round {
                Round::Floor => ctx.mk_floor(t),
                Round::Ceiling => ctx.mk_ceiling(t),
            }
        };
        Some(if self.offset.is_zero() {
            rounded
        } else {
            let k = ctx.mk_real(QQ::of_zz(&self.offset));
            ctx.mk_add(&[rounded, k])
        })
    }

    /// This virtual term as an affine vector that equals it under
    /// constraints, added to `side`, that hold in `model` (see
    /// [`floor_of`]).
    ///
    /// # Errors
    ///
    /// As [`floor_of`]: [`ProjectionError::Unbound`] if `model` lacks a
    /// value it needs.
    pub(super) fn linearize<'id>(
        &self,
        ctx: &mut Context<'id>,
        model: &Interpretation<'id>,
        side: &mut Vec<Constraint>,
    ) -> Result<QQVector, ProjectionError> {
        let mut v = match self.round {
            Round::Floor => floor_of(ctx, model, &self.term, side)?,
            // `ceil(t) = -floor(-t)`.
            Round::Ceiling => -floor_of(ctx, model, &-&self.term, side)?,
        };
        v.add_term(CONST_DIM, QQ::of_zz(&self.offset));
        Ok(v)
    }

    /// The value of this virtual term in `model`.
    ///
    /// # Errors
    ///
    /// Returns [`ProjectionError::Unbound`] if `model` lacks a value it
    /// needs.
    pub fn value<'id>(
        &self,
        ctx: &Context<'id>,
        model: &Interpretation<'id>,
    ) -> Result<ZZ, ProjectionError> {
        Ok(self.round.apply(&value(ctx, model, &self.term)?) + self.offset.clone())
    }
}

/// A bound on `x` from one constraint: the virtual term, and its value.
struct Bound {
    vt: IntVirtualTerm,
    value: ZZ,
}

/// Select an integer virtual term for the `Int` constant `x` from the
/// literals of an implicant that holds in `model`, such that substituting
/// it for `x` (see [`int_substitution`]) keeps the literals true in
/// `model`.
///
/// Literals are first made linear using the model: `floor(t)` and
/// `mod(t, k)` (for a constant `k`) are replaced by linear terms that equal
/// them under constraints that hold in the model, over the symbols and
/// floor atoms (floors of terms over `Real` symbols; see
/// [`dim_of_term`](crate::linalg::affine::dim_of_term)). Let `delta` be the
/// least common multiple of the divisors these constraints (and so the
/// literals) put on `x`. The virtual term is then, in this order of
/// preference: the term an equation gives `x`; the greatest lower bound on
/// `x` in `model`, rounded to an integer that meets it and shifted up (by
/// less than `delta`) to be congruent to `x` modulo `delta`; the least
/// upper bound, likewise shifted down; or, if nothing bounds `x`, the
/// remainder of `x` modulo `delta`. For given literals, finitely many
/// virtual terms are possible, whatever the model.
///
/// The literals that mention `x` must be linear arithmetic literals (atoms
/// or negated atoms over numeric symbols, with `floor` and `mod` by
/// constants) that hold in `model`; the others are ignored.
///
/// # Errors
///
/// Returns [`ProjectionError::NotInt`] if `x` is not an `Int` constant,
/// [`ProjectionError::Nonlinear`] (naming `x`) if a literal mentioning `x`
/// is not a linear arithmetic literal, [`ProjectionError::Unsatisfied`] if
/// one does not hold in `model`, [`ProjectionError::Unbound`] if `model`
/// lacks a value it needs, and [`ProjectionError::Mixed`] if a term that
/// must be integer-valued (`x`, or the argument or divisor of a `mod`) has
/// a value that is not an integer.
pub fn mbp_int_term<'id>(
    ctx: &mut Context<'id>,
    model: &Interpretation<'id>,
    x: Symbol<'id>,
    literals: &[Formula<'id>],
) -> Result<IntVirtualTerm, ProjectionError> {
    check_int(ctx, x)?;
    let mut constraints = Vec::new();
    for &lit in literals {
        if ctx.symbols(lit).contains(&x) {
            linearize_literal(ctx, model, Some(x), lit, &mut constraints)?;
        }
    }
    int_term(ctx, model, x, &constraints)
}

/// [`mbp_int_term`] for the linear constraints of the literals, which hold
/// in `model`. Constraints that do not mention `x` are ignored, and `x`
/// must not occur in opaque coordinates (as it does not, in the floor
/// atoms of linearised literals).
pub(super) fn int_term<'id>(
    ctx: &Context<'id>,
    model: &Interpretation<'id>,
    x: Symbol<'id>,
    constraints: &[Constraint],
) -> Result<IntVirtualTerm, ProjectionError> {
    check_int(ctx, x)?;
    let dim = dim_of_sym(x);
    let x_val = integer(&value(ctx, model, &QQVector::of_term(dim, QQ::one()))?)?;
    cooper(ctx, model, dim, &x_val, constraints)
}

/// The integer virtual term [`mbp_int_term`] selects for the coordinate
/// `dim`, which has the integer value `x_val`, from linear constraints that
/// hold in `model` (with `dim` at `x_val`). The virtual term does not
/// mention `dim`.
pub(super) fn cooper<'id>(
    ctx: &Context<'id>,
    model: &Interpretation<'id>,
    dim: Dim,
    x_val: &ZZ,
    constraints: &[Constraint],
) -> Result<IntVirtualTerm, ProjectionError> {
    let mut delta = ZZ::one();
    for constraint in constraints {
        if let Constraint::Divides(m, v) = constraint {
            let scale = denominators(v);
            let a = integer(&(v.coeff(dim) * QQ::of_zz(&scale)))?.abs();
            if !a.is_zero() {
                let m = m.clone() * scale;
                delta = delta.lcm(&m.idiv(&m.gcd(&a), Rounding::Floor));
            }
        }
    }
    let mut lower: Option<Bound> = None;
    let mut upper: Option<Bound> = None;
    for constraint in constraints {
        let Constraint::Compare(op, v) = constraint else {
            continue;
        };
        let (a, t) = v.clone().pivot(dim);
        if a.is_zero() {
            continue;
        }
        // `a*x + t op 0`: `x` is compared with `b = -t/a`.
        let b = t.scalar_mul(&-a.inverse());
        let below = a.is_positive();
        let (round, adjust) = match (op, below) {
            (ArithCmp::Eq, _) => return Ok(IntVirtualTerm::new(b, Round::Floor, ZZ::zero())),
            // `x <= b`, `x < b`, `x >= b`, `x > b`.
            (ArithCmp::Leq, true) => (Round::Floor, ZZ::zero()),
            (ArithCmp::Lt, true) => (Round::Ceiling, -ZZ::one()),
            (ArithCmp::Leq, false) => (Round::Ceiling, ZZ::zero()),
            (ArithCmp::Lt, false) => (Round::Floor, ZZ::one()),
        };
        let bound = round.apply(&value(ctx, model, &b)?) + adjust.clone();
        // `x - bound` rounded towards zero to a multiple of `delta`: the
        // offset keeps the term between the bound and `x`.
        let mut shift = (x_val.clone() - bound.clone()).modulo(&delta, Rounding::Floor);
        if below && !shift.is_zero() {
            shift -= delta.clone();
        }
        let candidate = Bound {
            value: bound + shift.clone(),
            vt: IntVirtualTerm::new(b, round, adjust + shift),
        };
        if below {
            if upper.as_ref().is_none_or(|u| candidate.value < u.value) {
                upper = Some(candidate);
            }
        } else if lower.as_ref().is_none_or(|l| candidate.value > l.value) {
            lower = Some(candidate);
        }
    }
    Ok(match lower.or(upper) {
        Some(bound) => bound.vt,
        // Nothing bounds `x`: only its remainder modulo `delta` matters.
        None => IntVirtualTerm::constant(x_val.modulo(&delta, Rounding::Floor)),
    })
}

fn check_int<'id>(ctx: &Context<'id>, x: Symbol<'id>) -> Result<(), ProjectionError> {
    if *ctx.typ_symbol(x) == Typ::Int {
        Ok(())
    } else {
        Err(ProjectionError::NotInt {
            symbol: ctx.show_symbol(x).to_string(),
        })
    }
}

/// Substitute the integer virtual term `vt` for the `Int` constant `x` in
/// `phi`. The result implies `exists x. phi`, since `vt` is an integer.
///
/// # Errors
///
/// Returns [`ProjectionError::NotInt`] if `x` is not an `Int` constant,
/// [`ProjectionError::Coordinate`] if `vt` has a dimension that is not a
/// symbol or term of `ctx`, [`ProjectionError::Circular`] if `vt`
/// mentions `x`, and [`ProjectionError::Substitution`] if substituting it
/// fails (`phi` uses a free variable at two types, or `vt` mentions an
/// opaque term with free variables).
pub fn int_substitution<'id>(
    ctx: &mut Context<'id>,
    x: Symbol<'id>,
    vt: &IntVirtualTerm,
    phi: Formula<'id>,
) -> Result<Formula<'id>, ProjectionError> {
    check_int(ctx, x)?;
    let term = vt.to_term(ctx).ok_or_else(|| ProjectionError::Coordinate {
        vector: format!("{:?}", vt.term),
    })?;
    if ctx.symbols(term).contains(&x) {
        return Err(ProjectionError::Circular {
            symbol: ctx.show_symbol(x).to_string(),
        });
    }
    let map = SymbolMap::from([(x, Expr::ArithTerm(term))]);
    match substitute_map(ctx, &map, phi.into()) {
        Ok(Expr::Formula(f)) => Ok(f),
        // Unreachable: substitution preserves sorts.
        Ok(_) => Err(ProjectionError::Circular {
            symbol: ctx.show_symbol(x).to_string(),
        }),
        Err(e) => Err(ProjectionError::Substitution(e)),
    }
}
