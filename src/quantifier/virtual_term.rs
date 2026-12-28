//! Virtual terms over the reals: their substitution (Loos–Weispfenning) and
//! their model-based selection.

use std::cell::RefCell;

use super::integer::cooper;
use super::linear::{integer, linearize_literal, Constraint};
use super::{value, ProjectionError};
use crate::interpretation::Interpretation;
use crate::linalg::affine::{
    const_of_linterm, dim_of_sym, dim_of_term, linterm_of, of_linterm, term_of_dim, CONST_DIM,
};
use crate::linalg::{Dim, QQVector};
use crate::num::QQ;
use crate::syntax::traverse::{try_memo_dfs, Step};
use crate::syntax::{
    rewrite, ArithCmp, ArithTerm, ArithTermView, Atom, Context, Expr, Formula, FormulaView, Symbol,
    Typ,
};

/// A virtual term for a real constant `x`: a value for `x` that may lie
/// "between" the values of terms, which a formula over linear atoms cannot
/// tell apart from a nearby real.
///
/// Terms are affine vectors over symbols (see [`crate::linalg::affine`]).
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum VirtualTerm {
    /// `x` is the term.
    Term(QQVector),
    /// `x` is the term plus a positive infinitesimal: above it, but below
    /// any larger value of the other atoms' bounds.
    PlusEpsilon(QQVector),
    /// `x` is below every bound.
    MinusInfinity,
}

/// The result of substituting a virtual term into a linear atom.
enum Substituted {
    Const(bool),
    /// `w op 0`.
    Atom(ArithCmp, QQVector),
}

/// Substitute `vt` for dimension `x` in the atom `v op 0`.
fn substitute_atom(op: ArithCmp, v: QQVector, x: Dim, vt: &VirtualTerm) -> Substituted {
    let (a, s) = v.pivot(x);
    if a.is_zero() {
        return Substituted::Atom(op, s);
    }
    // The atom is `a*x + s op 0`.
    match vt {
        VirtualTerm::Term(t) => Substituted::Atom(op, s + t.scalar_mul(&a)),
        VirtualTerm::PlusEpsilon(t) => {
            // `a*(t + eps) + s` differs from `a*t + s` by `a*eps`: never
            // zero, and of `a`'s sign.
            let w = s + t.scalar_mul(&a);
            match op {
                ArithCmp::Eq => Substituted::Const(false),
                _ if a.is_negative() => Substituted::Atom(ArithCmp::Leq, w),
                _ => Substituted::Atom(ArithCmp::Lt, w),
            }
        }
        // `a*x + s` tends to `-a * infinity`.
        VirtualTerm::MinusInfinity => Substituted::Const(op != ArithCmp::Eq && a.is_positive()),
    }
}

/// Does `val op 0` hold?
fn compare_zero(op: ArithCmp, val: &QQ) -> bool {
    match op {
        ArithCmp::Eq => val.is_zero(),
        ArithCmp::Leq => !val.is_positive(),
        ArithCmp::Lt => val.is_negative(),
    }
}

fn build<'id>(ctx: &mut Context<'id>, atom: Substituted) -> Formula<'id> {
    match atom {
        Substituted::Const(true) => ctx.mk_true(),
        Substituted::Const(false) => ctx.mk_false(),
        Substituted::Atom(op, w) => {
            if let Some(c) = const_of_linterm(&w) {
                return if compare_zero(op, &c) {
                    ctx.mk_true()
                } else {
                    ctx.mk_false()
                };
            }
            #[expect(
                clippy::expect_used,
                reason = "every dimension of `w` is one of an atom of `ctx` or of the virtual term, which `virtual_substitution` checks"
            )]
            let t = of_linterm(ctx, &w).expect("dimensions of symbols");
            let zero = ctx.mk_zero();
            ctx.mk_compare(op, t, zero)
        }
    }
}

fn check_real<'id>(ctx: &Context<'id>, x: Symbol<'id>) -> Result<(), ProjectionError> {
    if *ctx.typ_symbol(x) == Typ::Real {
        Ok(())
    } else {
        Err(ProjectionError::NotReal {
            symbol: ctx.show_symbol(x).to_string(),
        })
    }
}

fn nonlinear<'id>(ctx: &Context<'id>, x: Symbol<'id>) -> ProjectionError {
    ProjectionError::Nonlinear {
        symbol: ctx.show_symbol(x).to_string(),
    }
}

/// `t` as an affine vector in which `x` has a coordinate, and so do the
/// maximal subterms that do not mention `x` and are not linear (as opaque
/// terms; see [`dim_of_term`]). `None` if `x` occurs other than linearly.
fn linear_in<'id>(ctx: &Context<'id>, x: Symbol<'id>, t: ArithTerm<'id>) -> Option<QQVector> {
    /// How a node's vector is computed from its children's.
    enum Op {
        Add,
        Mul,
        Div,
        Neg,
    }
    let constant = |v: &QQVector| const_of_linterm(v).ok_or(());
    let result = try_memo_dfs(
        &mut (),
        t,
        |(), &t| {
            if !ctx.symbols(t).contains(&x) {
                let v = linterm_of(ctx, t)
                    .unwrap_or_else(|_| QQVector::of_term(dim_of_term(t), QQ::one()));
                return Ok(Step::Done(v));
            }
            Ok(match ctx.view_arith_term(t) {
                ArithTermView::App(sym, args) if args.is_empty() => {
                    Step::Done(QQVector::of_term(dim_of_sym(sym), QQ::one()))
                }
                ArithTermView::Add(ts) => Step::Children(ts, Op::Add),
                ArithTermView::Mul(ts) => Step::Children(ts, Op::Mul),
                ArithTermView::Div(a, b) => Step::Children(vec![a, b], Op::Div),
                ArithTermView::Neg(a) => Step::Children(vec![a], Op::Neg),
                _ => return Err(()),
            })
        },
        |(), op, vs: Vec<QQVector>| match (op, vs.as_slice()) {
            (Op::Add, _) => Ok(vs.iter().fold(QQVector::zero(), |acc, v| acc + v)),
            (Op::Mul, _) => {
                let mut product = QQVector::of_term(CONST_DIM, QQ::one());
                for v in &vs {
                    product = match constant(&product) {
                        Ok(k) => v.scalar_mul(&k),
                        Err(()) => product.scalar_mul(&constant(v)?),
                    };
                }
                Ok(product)
            }
            (Op::Div, [a, b]) => {
                let k = constant(b)?.checked_inverse().ok_or(())?;
                Ok(a.scalar_mul(&k))
            }
            (Op::Neg, [a]) => Ok(-a),
            // Unreachable: each operator is given its arity's children.
            _ => Err(()),
        },
    );
    result.ok()
}

/// `s - t` as an affine vector, linear in `x` (see [`linear_in`]).
fn difference<'id>(
    ctx: &Context<'id>,
    x: Symbol<'id>,
    s: ArithTerm<'id>,
    t: ArithTerm<'id>,
) -> Option<QQVector> {
    Some(linear_in(ctx, x, s)? - linear_in(ctx, x, t)?)
}

/// Substitute the virtual term `vt` for the real constant `x` in `phi`.
///
/// Each atom of `phi` that mentions `x` is replaced by the truth of the
/// atom at `vt`: for a term, its value there; for `t + eps` and minus
/// infinity, the value the atom takes on every `x` close enough above `t`
/// or far enough below every bound. Other atoms are unchanged. Since an
/// atom's value is constant on those ranges, so is `phi`'s, and in
/// particular the result implies `exists x. phi`, whatever `vt` is. Other
/// subterms of the atoms are left as they are.
///
/// # Errors
///
/// Returns [`ProjectionError::NotReal`] if `x` is not a `Real` constant,
/// [`ProjectionError::Coordinate`] if `vt` has a coordinate that is not the
/// dimension of an arithmetic symbol or term of `ctx`,
/// [`ProjectionError::Circular`] if `vt` mentions `x`, and
/// [`ProjectionError::Nonlinear`] if `x` occurs anywhere but linearly in
/// arithmetic atoms (under no bound variable, `ite`, function application,
/// `floor` or other nonlinear operator).
pub fn virtual_substitution<'id>(
    ctx: &mut Context<'id>,
    x: Symbol<'id>,
    vt: &VirtualTerm,
    phi: Formula<'id>,
) -> Result<Formula<'id>, ProjectionError> {
    check_real(ctx, x)?;
    let dim = dim_of_sym(x);
    if let VirtualTerm::Term(t) | VirtualTerm::PlusEpsilon(t) = vt {
        // So that every atom built from `t` is a term of `ctx` (see `build`).
        if of_linterm(ctx, t).is_none() {
            return Err(ProjectionError::Coordinate {
                vector: format!("{t:?}"),
            });
        }
        if !t.coeff(dim).is_zero() {
            return Err(ProjectionError::Circular {
                symbol: ctx.show_symbol(x).to_string(),
            });
        }
    }
    let failed = RefCell::new(false);
    let up = |ctx: &mut Context<'id>, e: Expr<'id>| -> Expr<'id> {
        let Expr::Formula(f) = e else { return e };
        let FormulaView::Atom(Atom::Arith(op, s, t)) = ctx.view_formula(f) else {
            return e;
        };
        if *failed.borrow() || !ctx.symbols(f).contains(&x) {
            return e;
        }
        match difference(ctx, x, s, t) {
            Some(v) => build(ctx, substitute_atom(op, v, dim, vt)).into(),
            None => {
                *failed.borrow_mut() = true;
                e
            }
        }
    };
    // The rewriter maps atoms to closed formulas, so it cannot fail.
    let result = rewrite(ctx, None, Some(&up), phi.into());
    let result = match result {
        Ok(Expr::Formula(f)) if !failed.into_inner() => f,
        _ => return Err(nonlinear(ctx, x)),
    };
    // What is left of `x` is outside the atoms we could rewrite.
    if ctx.symbols(result).contains(&x) {
        return Err(nonlinear(ctx, x));
    }
    Ok(result)
}

/// The literal `lit`, which mentions `x`, as a constraint `v op 0` that
/// holds in `model`.
fn literal_constraint<'id>(
    ctx: &Context<'id>,
    model: &Interpretation<'id>,
    x: Symbol<'id>,
    lit: Formula<'id>,
) -> Result<(ArithCmp, QQVector), ProjectionError> {
    let (negated, atom) = match ctx.view_formula(lit) {
        FormulaView::Not(g) => (true, g),
        _ => (false, lit),
    };
    let FormulaView::Atom(Atom::Arith(op, s, t)) = ctx.view_formula(atom) else {
        return Err(nonlinear(ctx, x));
    };
    let v = difference(ctx, x, s, t).ok_or_else(|| nonlinear(ctx, x))?;
    let (op, v) = if negated {
        match op {
            ArithCmp::Leq => (ArithCmp::Lt, -v),
            ArithCmp::Lt => (ArithCmp::Leq, -v),
            // `v != 0`: whichever side of zero `v` is on.
            ArithCmp::Eq if value(ctx, model, &v)?.is_negative() => (ArithCmp::Lt, v),
            ArithCmp::Eq => (ArithCmp::Lt, -v),
        }
    } else {
        (op, v)
    };
    if compare_zero(op, &value(ctx, model, &v)?) {
        Ok((op, v))
    } else {
        Err(ProjectionError::Unsatisfied)
    }
}

/// Select a virtual term for the real constant `x` from the literals of an
/// implicant that holds in `model`, such that substituting it (see
/// [`virtual_substitution`]) for `x` in the literals gives a formula that
/// still holds in `model`.
///
/// The virtual term is `t` for an equation `x = t` among the literals (or
/// a non-strict bound `t` that `x` meets in `model`), otherwise `t + eps`
/// for the largest lower bound `t` on `x` in `model`, otherwise minus
/// infinity. So there are finitely many possible answers for a given set
/// of literals, whatever the model: each is minus infinity or built from a
/// bound on `x` that one of the literals gives.
///
/// The literals that mention `x` must be linear arithmetic literals
/// (atoms, or negated atoms) that hold in `model`; the others are ignored.
///
/// # Errors
///
/// Returns [`ProjectionError::NotReal`] if `x` is not a `Real` constant,
/// [`ProjectionError::Nonlinear`] if a literal mentioning `x` is not linear
/// in `x`, [`ProjectionError::Unsatisfied`] if one does not hold in `model`,
/// and [`ProjectionError::Unbound`] if `model` lacks a value it needs.
pub fn mbp_virtual_term<'id>(
    ctx: &Context<'id>,
    model: &Interpretation<'id>,
    x: Symbol<'id>,
    literals: &[Formula<'id>],
) -> Result<VirtualTerm, ProjectionError> {
    check_real(ctx, x)?;
    let dim = dim_of_sym(x);
    let mut constraints = Vec::new();
    for &lit in literals {
        if ctx.symbols(lit).contains(&x) {
            constraints.push(literal_constraint(ctx, model, x, lit)?);
        }
    }
    if constraints.is_empty() {
        // `x` is unconstrained (and need not have a value).
        return Ok(VirtualTerm::MinusInfinity);
    }
    let x_val = value(ctx, model, &QQVector::of_term(dim, QQ::one()))?;
    let mut lower: Option<(QQVector, QQ)> = None;
    for (op, v) in constraints {
        let (a, s) = v.pivot(dim);
        if a.is_zero() {
            continue;
        }
        // `a*x + s op 0`, so `x` is compared with `-s/a`.
        let bound = s.scalar_mul(&-a.inverse());
        let bound_val = value(ctx, model, &bound)?;
        match op {
            ArithCmp::Eq => return Ok(VirtualTerm::Term(bound)),
            ArithCmp::Leq if bound_val == x_val => return Ok(VirtualTerm::Term(bound)),
            _ if a.is_negative() => {
                if lower.as_ref().is_none_or(|(_, best)| bound_val > *best) {
                    lower = Some((bound, bound_val));
                }
            }
            _ => {}
        }
    }
    Ok(lower.map_or(VirtualTerm::MinusInfinity, |(t, _)| {
        VirtualTerm::PlusEpsilon(t)
    }))
}

/// Select a term (with no infinitesimals or infinities) for the real
/// constant `x` from the literals of an implicant that holds in `model`,
/// such that substituting it for `x` keeps the literals true in `model`:
/// a model-based projection to a term, as SRK's `select_real_term`.
///
/// Literals are first made linear using the model, as for
/// [`mbp_int_term`](super::mbp_int_term). If `x` occurs in no floor atom,
/// the term is, in this order of preference: the term an equation gives `x`
/// (or a non-strict bound that `x` meets in `model`); the greatest lower bound on `x` in `model`, if it
/// is non-strict, and otherwise the least upper bound if that is; the
/// midpoint of the greatest lower and least upper bounds; the greatest
/// lower bound plus one, or the least upper bound minus one, if there is
/// only one; or zero. Otherwise, with the floor atoms that mention `x`
/// taken as parameters (and their defining bounds among the constraints),
/// that term `s` is selected for `x`; then each atom in turn is
/// eliminated from the constraints with `s` for `x`, as an integer, by the
/// term [`mbp_int_term`](super::mbp_int_term) would select, which is
/// substituted for it in `s`. So there are finitely many possible answers
/// for given literals, whatever the model.
///
/// The literals that mention `x` must be linear arithmetic literals that
/// hold in `model` (with `floor` and `mod` by constants); the others are
/// ignored.
///
/// # Errors
///
/// Returns [`ProjectionError::NotReal`] if `x` is not a `Real` constant,
/// [`ProjectionError::Nonlinear`] (naming `x`) if a literal mentioning `x`
/// is not a linear arithmetic literal, [`ProjectionError::Unsatisfied`] if
/// one does not hold in `model`, [`ProjectionError::Unbound`] if `model`
/// lacks a value it needs, and [`ProjectionError::Mixed`] if a term that
/// must be integer-valued (the argument or divisor of a `mod`, or a floor
/// atom) has a value that is not an integer.
pub fn select_real_term<'id>(
    ctx: &mut Context<'id>,
    model: &Interpretation<'id>,
    x: Symbol<'id>,
    literals: &[Formula<'id>],
) -> Result<QQVector, ProjectionError> {
    check_real(ctx, x)?;
    let mut constraints = Vec::new();
    for &lit in literals {
        if ctx.symbols(lit).contains(&x) {
            linearize_literal(ctx, model, Some(x), lit, &mut constraints)?;
        }
    }
    real_term(ctx, model, x, &constraints)
}

/// A bound on `x`: the term, its value, and whether it is strict.
struct RealBound {
    term: QQVector,
    value: QQ,
    strict: bool,
}

impl RealBound {
    /// Is this a tighter bound than `other` (greater, for a lower bound, if
    /// `lower`, otherwise smaller), or as tight and strict?
    fn tighter(&self, other: &Self, lower: bool) -> bool {
        let tighter = if lower {
            self.value > other.value
        } else {
            self.value < other.value
        };
        tighter || (self.value == other.value && self.strict)
    }
}

/// [`select_real_term`] for the linear constraints of the literals, which
/// hold in `model`. Constraints that do not mention `x` are ignored.
pub(super) fn real_term<'id>(
    ctx: &mut Context<'id>,
    model: &Interpretation<'id>,
    x: Symbol<'id>,
    constraints: &[Constraint],
) -> Result<QQVector, ProjectionError> {
    check_real(ctx, x)?;
    let dim = dim_of_sym(x);
    let mut atoms: Vec<Dim> = Vec::new();
    for c in constraints {
        for (d, _) in c.vector().iter() {
            if !atoms.contains(&d)
                && term_of_dim(ctx, d).is_some_and(|t| ctx.symbols(t).contains(&x))
            {
                atoms.push(d);
            }
        }
    }
    if atoms.is_empty() {
        return lw_term(ctx, model, x, constraints);
    }
    // The atoms' definitions, which the constraints need not carry (an atom
    // can come from a move rather than from linearising a literal).
    let mut constraints = constraints.to_vec();
    for &atom in &atoms {
        constraints.extend(definition(ctx, x, atom)?);
    }
    let constraints = constraints.as_slice();
    let mut s = lw_term(ctx, model, x, constraints)?;
    // With `s` for `x`, and the atoms (at their values in `model`) for
    // themselves, the constraints hold in `model`.
    let at = |v: &QQVector, d: Dim, r: &QQVector| {
        let (a, rest) = v.clone().pivot(d);
        rest + r.scalar_mul(&a)
    };
    let mut cs: Vec<Constraint> = constraints
        .iter()
        .map(|c| c.map(|v| at(v, dim, &s)))
        .collect();
    for atom in atoms {
        let atom_val = integer(&value(ctx, model, &QQVector::of_term(atom, QQ::one()))?)?;
        let vt = cooper(ctx, model, atom, &atom_val, &cs)?;
        let mut side = Vec::new();
        let r = vt.linearize(ctx, model, &mut side)?;
        cs = side
            .into_iter()
            .chain(cs.iter().map(|c| c.map(|v| at(v, atom, &r))))
            .collect();
        s = at(&s, atom, &r);
    }
    Ok(s)
}

/// The bounds `floor(u) <= u < floor(u) + 1` that define the floor atom at
/// `atom`, for `u` linear.
///
/// # Errors
///
/// Returns [`ProjectionError::Nonlinear`] (naming `x`) if `atom` is not a
/// floor of a linear term.
fn definition<'id>(
    ctx: &Context<'id>,
    x: Symbol<'id>,
    atom: Dim,
) -> Result<[Constraint; 2], ProjectionError> {
    let u = term_of_dim(ctx, atom)
        .and_then(|t| match ctx.view_arith_term(t) {
            ArithTermView::Floor(a) => linterm_of(ctx, a).ok(),
            _ => None,
        })
        .ok_or_else(|| nonlinear(ctx, x))?;
    let f = QQVector::of_term(atom, QQ::one());
    let mut above = u.clone() - &f;
    above.add_term(CONST_DIM, -QQ::one());
    Ok([
        Constraint::Compare(ArithCmp::Leq, f - &u),
        Constraint::Compare(ArithCmp::Lt, above),
    ])
}

/// The term [`select_real_term`] selects for `x` (at the coordinate
/// `dim`) when it occurs in no floor atom, from constraints that hold in
/// `model`: opaque coordinates are parameters.
fn lw_term<'id>(
    ctx: &Context<'id>,
    model: &Interpretation<'id>,
    x: Symbol<'id>,
    constraints: &[Constraint],
) -> Result<QQVector, ProjectionError> {
    let dim = dim_of_sym(x);
    let mut lower: Option<RealBound> = None;
    let mut upper: Option<RealBound> = None;
    let mut x_val = None;
    for constraint in constraints {
        let (op, v) = match constraint {
            Constraint::Compare(op, v) => (*op, v),
            Constraint::Divides(_, v) if v.coeff(dim).is_zero() => continue,
            // `x` is real, so in no divisibility constraint.
            Constraint::Divides(..) => return Err(ProjectionError::Mixed),
        };
        let (a, s) = v.clone().pivot(dim);
        if a.is_zero() {
            continue;
        }
        // `a*x + s op 0`, so `x` is compared with `-s/a`.
        let term = s.scalar_mul(&-a.inverse());
        let value = value(ctx, model, &term)?;
        let x_val = match &x_val {
            Some(v) => v,
            None => x_val.insert(value_of_symbol(ctx, model, x)?),
        };
        match op {
            ArithCmp::Eq => return Ok(term),
            ArithCmp::Leq if value == *x_val => return Ok(term),
            _ => {}
        }
        let bound = RealBound {
            term,
            value,
            strict: op == ArithCmp::Lt,
        };
        let (slot, is_lower) = if a.is_negative() {
            (&mut lower, true)
        } else {
            (&mut upper, false)
        };
        if slot
            .as_ref()
            .is_none_or(|best| bound.tighter(best, is_lower))
        {
            *slot = Some(bound);
        }
    }
    Ok(match (lower, upper) {
        (Some(l), _) if !l.strict => l.term,
        (_, Some(u)) if !u.strict => u.term,
        (Some(l), Some(u)) => (l.term + u.term).scalar_mul(&QQ::of_i64(2).inverse()),
        (Some(l), None) => l.term + QQVector::of_term(CONST_DIM, QQ::one()),
        (None, Some(u)) => u.term - QQVector::of_term(CONST_DIM, QQ::one()),
        // Nothing bounds `x`: any value will do.
        (None, None) => QQVector::zero(),
    })
}

fn value_of_symbol<'id>(
    ctx: &Context<'id>,
    model: &Interpretation<'id>,
    x: Symbol<'id>,
) -> Result<QQ, ProjectionError> {
    value(ctx, model, &QQVector::of_term(dim_of_sym(x), QQ::one()))
}
