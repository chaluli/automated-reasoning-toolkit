//! Conversion between affine arithmetic terms and rational vectors.
//!
//! An affine term `c0 + c1*x1 + ... + cn*xn` over symbols `xi` is
//! represented by the vector with `c0` at [`CONST_DIM`] and `ci` at
//! `dim_of_sym(xi)`. A term that is not affine in the symbols (such as
//! `floor(x)` for a real `x`) can stand for itself, as an opaque
//! coordinate at `dim_of_term(t)`.

use std::fmt;

use super::{Dim, QQVector};
use crate::num::{Rounding, QQ};
use crate::syntax::traverse::{try_memo_dfs, Step};
use crate::syntax::{ArithTerm, ArithTermView, Context, Expr, Symbol};

/// An arithmetic term contains a sub-expression that is not affine-linear.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Nonlinear;

impl fmt::Display for Nonlinear {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "term is not linear")
    }
}

impl std::error::Error for Nonlinear {}

/// Distinguished dimension reserved for the constant `1` coordinate of an
/// affine vector.
pub const CONST_DIM: Dim = Dim(-1);

/// Map a symbol to its dimension index. Always returns a non-negative
/// dimension distinct from [`CONST_DIM`].
pub fn dim_of_sym(sym: Symbol<'_>) -> Dim {
    Dim(i64::from(sym.index()))
}

/// Map an arithmetic term to its opaque dimension, below [`CONST_DIM`]
/// (and so distinct from every symbol's): a coordinate that stands for the
/// term's value. The same term always has the same dimension.
pub fn dim_of_term(t: ArithTerm<'_>) -> Dim {
    Dim(-2 - i64::from(t.index()))
}

/// Inverse of [`dim_of_term`]: the arithmetic term of `ctx` whose opaque
/// dimension is `dim`, or `None` if there is none.
pub fn term_of_dim<'id>(ctx: &Context<'id>, dim: Dim) -> Option<ArithTerm<'id>> {
    let index = (-2_i64).checked_sub(dim.0)?;
    ctx.arith_term_by_index(u32::try_from(index).ok()?)
}

/// Inverse of [`dim_of_sym`]: the symbol of `ctx` whose dimension is `dim`,
/// or `None` if there is none (in particular, for [`CONST_DIM`]).
pub fn sym_of_dim<'id>(ctx: &Context<'id>, dim: Dim) -> Option<Symbol<'id>> {
    u32::try_from(dim.0)
        .ok()
        .and_then(|i| ctx.symbol_by_index(i))
}

/// Represent the rational `k` as an affine vector: a single entry of
/// magnitude `k` at the constant dimension.
pub fn const_linterm(k: QQ) -> QQVector {
    QQVector::of_term(CONST_DIM, k)
}

/// Number of nonzero coordinates of an affine vector.
pub fn linterm_size(v: &QQVector) -> usize {
    v.len()
}

/// If `v` represents a constant rational (every coordinate other than
/// [`CONST_DIM`] is zero), return that rational.
pub fn const_of_linterm(v: &QQVector) -> Option<QQ> {
    let (k, rest) = v.clone().pivot(CONST_DIM);
    if rest.is_zero() {
        Some(k)
    } else {
        None
    }
}

/// Convert an arithmetic term to its affine-vector representation.
///
/// # Errors
///
/// Returns [`Nonlinear`] if `term` contains a sub-expression that cannot be
/// expressed as an affine combination of symbol values (uninterpreted
/// applications, bound variables, divisions by a non-constant, modulo /
/// floor over non-constants, array selects, and conditionals are all
/// rejected).
pub fn linterm_of<'id>(ctx: &Context<'id>, term: ArithTerm<'id>) -> Result<QQVector, Nonlinear> {
    /// How a node's vector is computed from its children's vectors.
    enum Op {
        Add,
        Mul,
        Div,
        Mod,
        Floor,
        Neg,
    }
    // The first nonlinear subterm stops the traversal.
    try_memo_dfs(
        &mut (),
        term,
        |(), &t| {
            Ok(match ctx.view_arith_term(t) {
                ArithTermView::Real(q) => Step::Done(const_linterm(q)),
                ArithTermView::App(sym, args) if args.is_empty() => {
                    Step::Done(QQVector::of_term(dim_of_sym(sym), QQ::one()))
                }
                ArithTermView::App(..)
                | ArithTermView::Var(..)
                | ArithTermView::Select(..)
                | ArithTermView::Ite(..) => return Err(Nonlinear),
                ArithTermView::Add(ts) => Step::Children(ts, Op::Add),
                ArithTermView::Mul(ts) => Step::Children(ts, Op::Mul),
                ArithTermView::Div(a, b) => Step::Children(vec![a, b], Op::Div),
                ArithTermView::Mod(a, b) => Step::Children(vec![a, b], Op::Mod),
                ArithTermView::Floor(a) => Step::Children(vec![a], Op::Floor),
                ArithTermView::Neg(a) => Step::Children(vec![a], Op::Neg),
            })
        },
        |(), op, vs: Vec<QQVector>| {
            match (op, vs.as_slice()) {
                (Op::Add, _) => Ok(vs.iter().fold(QQVector::zero(), |acc, v| acc + v)),
                (Op::Mul, _) => vs
                    .iter()
                    .try_fold(const_linterm(QQ::one()), |acc, v| mul_lin(&acc, v)),
                (Op::Div, [a, b]) => {
                    let k = constant_part(b)?.checked_inverse().ok_or(Nonlinear)?;
                    Ok(a.scalar_mul(&k))
                }
                (Op::Mod, [a, b]) => {
                    let (ka, kb) = (constant_part(a)?, constant_part(b)?);
                    let r = ka.checked_modulo(&kb, Rounding::Euclid).ok_or(Nonlinear)?;
                    Ok(const_linterm(r))
                }
                (Op::Floor, [a]) => Ok(const_linterm(QQ::of_zz(&constant_part(a)?.floor()))),
                (Op::Neg, [a]) => Ok(-a),
                // Unreachable: each operator is given its arity's children.
                (Op::Div | Op::Mod | Op::Floor | Op::Neg, _) => Err(Nonlinear),
            }
        },
    )
}

/// Extract the single constant coefficient of `v`.
///
/// # Errors
///
/// Returns [`Nonlinear`] if `v` has any non-constant coordinate.
fn constant_part(v: &QQVector) -> Result<QQ, Nonlinear> {
    let (k, rest) = v.clone().pivot(CONST_DIM);
    if rest.is_zero() {
        Ok(k)
    } else {
        Err(Nonlinear)
    }
}

/// Multiply two affine vectors.
///
/// # Errors
///
/// Returns [`Nonlinear`] unless at least one of them is a constant.
fn mul_lin(x: &QQVector, y: &QQVector) -> Result<QQVector, Nonlinear> {
    if let Ok(kx) = constant_part(x) {
        Ok(y.scalar_mul(&kx))
    } else if let Ok(ky) = constant_part(y) {
        Ok(x.scalar_mul(&ky))
    } else {
        Err(Nonlinear)
    }
}

/// Inverse of [`linterm_of`]: the term `c0 + c1*x1 + ... + cn*xn` for the
/// vector with `c0` at [`CONST_DIM`] and `ci` at `dim_of_sym(xi)` (or at
/// `dim_of_term(xi)`, for a term `xi`).
///
/// Returns `None` if some nonzero coordinate other than [`CONST_DIM`] is not
/// the dimension of an arithmetic symbol or term of `ctx`.
pub fn of_linterm<'id>(ctx: &mut Context<'id>, v: &QQVector) -> Option<ArithTerm<'id>> {
    let mut summands: Vec<ArithTerm<'id>> = Vec::new();
    for (dim, coeff) in v.iter() {
        if dim == CONST_DIM {
            summands.push(ctx.mk_real(coeff.clone()));
            continue;
        }
        let t = if dim < CONST_DIM {
            term_of_dim(ctx, dim)?
        } else {
            let Ok(Expr::ArithTerm(t)) = ctx.mk_const(sym_of_dim(ctx, dim)?) else {
                return None;
            };
            t
        };
        let term = if *coeff == QQ::one() {
            t
        } else {
            let c = ctx.mk_real(coeff.clone());
            ctx.mk_mul(&[c, t])
        };
        summands.push(term);
    }
    Some(ctx.mk_add(&summands))
}

/// Evaluate an affine vector under an interpretation `interp` of the symbols
/// of `ctx`; the coordinate at [`CONST_DIM`] contributes its coefficient.
///
/// Returns `None` if some nonzero coordinate other than [`CONST_DIM`] is not
/// the dimension of a symbol of `ctx`.
pub fn evaluate_linterm<'id>(
    ctx: &Context<'id>,
    interp: impl Fn(Symbol<'id>) -> QQ,
    v: &QQVector,
) -> Option<QQ> {
    let mut sum = QQ::zero();
    for (dim, coeff) in v.iter() {
        let val = if dim == CONST_DIM {
            coeff.clone()
        } else {
            interp(sym_of_dim(ctx, dim)?) * coeff
        };
        sum += val;
    }
    Some(sum)
}

/// Like [`evaluate_linterm`] but parameterised over raw dimensions; the
/// constant coordinate is fixed to evaluate to `1`.
pub fn evaluate_affine<F: Fn(Dim) -> QQ>(interp: F, v: &QQVector) -> QQ {
    let mut sum = QQ::zero();
    for (dim, coeff) in v.iter() {
        let val = if dim == CONST_DIM {
            coeff.clone()
        } else {
            interp(dim) * coeff
        };
        sum += val;
    }
    sum
}

/// Build an arithmetic term from a rational vector, interpreting each
/// coordinate `(d, c)` as `c * term_of_dim(d)`.
pub fn term_of_vec<'id, F: FnMut(&mut Context<'id>, Dim) -> ArithTerm<'id>>(
    ctx: &mut Context<'id>,
    mut term_of_dim: F,
    v: &QQVector,
) -> ArithTerm<'id> {
    let entries: Vec<(Dim, QQ)> = v.iter().map(|(d, c)| (d, c.clone())).collect();
    let mut summands: Vec<ArithTerm<'id>> = Vec::new();
    for (dim, coeff) in entries {
        let dim_term = term_of_dim(ctx, dim);
        let coeff_term = ctx.mk_real(coeff);
        summands.push(ctx.mk_mul(&[coeff_term, dim_term]));
    }
    ctx.mk_add(&summands)
}

#[cfg(test)]
mod properties {
    use proptest::prelude::*;

    use super::*;
    use crate::linalg::testing::{dim, vector_in};
    use crate::num::testing::{frac, qq};
    use crate::num::Rounding;
    use crate::syntax::testing::{arity, model, term, with_fixture, Fixture, Model};

    fn const_value<'id>(m: &Model<'id>, s: Symbol<'id>) -> QQ {
        m.consts
            .iter()
            .find_map(|(t, v)| (*t == s).then(|| v.clone()))
            .unwrap_or_else(QQ::zero)
    }

    /// A recipe for a term `linterm_of` must accept: symbols and literals
    /// combined by `+`, `-`, products with at most one non-constant factor
    /// (in any position), division by a nonzero constant, and `floor`/`mod`
    /// of constants.
    #[derive(Debug, Clone)]
    enum LinR {
        Sym(usize),
        Lit(i64, i64),
        Add(Vec<LinR>),
        /// The product of the literals `consts`, with the linear factor (if
        /// any) inserted at position `pos` (modulo the number of positions).
        Product(Vec<(i64, i64)>, Option<Box<LinR>>, usize),
        Div(Box<LinR>, i64),
        Neg(Box<LinR>),
        FloorConst(i64, i64),
        ModConst(i64, i64),
    }

    fn nonzero() -> impl Strategy<Value = i64> + Clone {
        prop_oneof![-4_i64..=-1, 1_i64..=4]
    }

    fn lin_term() -> impl Strategy<Value = LinR> {
        let leaf = prop_oneof![
            (0_usize..4).prop_map(LinR::Sym),
            (-4_i64..=4, 1_i64..=3).prop_map(|(n, d)| LinR::Lit(n, d)),
            (-9_i64..=9, 1_i64..=3).prop_map(|(n, d)| LinR::FloorConst(n, d)),
            (-9_i64..=9, nonzero()).prop_map(|(a, b)| LinR::ModConst(a, b)),
        ];
        leaf.prop_recursive(4, 24, 3, |inner| {
            prop_oneof![
                prop::collection::vec(inner.clone(), arity()).prop_map(LinR::Add),
                (
                    // With the linear factor, at most `arity()` factors.
                    prop::collection::vec((-3_i64..=3, 1_i64..=3), 0..*arity().end()),
                    prop::option::of(inner.clone().prop_map(Box::new)),
                    0_usize..8,
                )
                    .prop_map(|(ks, t, pos)| LinR::Product(ks, t, pos)),
                (inner.clone(), nonzero()).prop_map(|(t, k)| LinR::Div(Box::new(t), k)),
                inner.prop_map(|t| LinR::Neg(Box::new(t))),
            ]
        })
    }

    fn build_lin<'id>(fx: &mut Fixture<'id>, t: &LinR) -> ArithTerm<'id> {
        match t {
            LinR::Sym(i) => {
                let syms: Vec<Symbol<'id>> = fx.ints.iter().chain(&fx.reals).copied().collect();
                match syms.get(*i % syms.len().max(1)).copied() {
                    Some(s) => fx.arith_const(s),
                    None => fx.ctx.mk_zero(),
                }
            }
            LinR::Lit(n, d) => fx.ctx.mk_real(frac(*n, *d)),
            LinR::Add(ts) => {
                let ts: Vec<_> = ts.iter().map(|t| build_lin(fx, t)).collect();
                fx.ctx.mk_add(&ts)
            }
            LinR::Product(ks, t, pos) => {
                let mut factors: Vec<_> = ks
                    .iter()
                    .map(|(n, d)| fx.ctx.mk_real(frac(*n, *d)))
                    .collect();
                if let Some(t) = t {
                    let t = build_lin(fx, t);
                    factors.insert(pos % (factors.len() + 1), t);
                }
                fx.ctx.mk_mul(&factors)
            }
            LinR::Div(t, k) => {
                let (t, k) = (build_lin(fx, t), fx.ctx.mk_int(*k));
                fx.ctx.mk_div(t, k)
            }
            LinR::Neg(t) => {
                let t = build_lin(fx, t);
                fx.ctx.mk_neg(t)
            }
            LinR::FloorConst(n, d) => {
                let q = fx.ctx.mk_real(frac(*n, *d));
                fx.ctx.mk_floor(q)
            }
            LinR::ModConst(a, b) => {
                let (a, b) = (fx.ctx.mk_int(*a), fx.ctx.mk_int(*b));
                let m = fx.ctx.mk_mod(a, b, Rounding::Euclid);
                #[expect(clippy::expect_used, reason = "both operands are Int literals")]
                m.expect("mod of Int literals")
            }
        }
    }

    proptest! {
        /// `sym_of_dim` inverts `dim_of_sym` on the context's symbols and is
        /// `None` on every other dimension.
        #[test]
        fn dims_and_symbols_round_trip(n in 0_usize..8, other in dim(-3..20), k in qq()) {
            with_fixture(|fx| {
                for i in 0..n {
                    fx.ctx.mk_symbol(&format!("s{i}"), crate::syntax::Typ::Real);
                }
                let syms: Vec<Symbol<'_>> = fx.ctx.symbols_iter().collect();
                for s in &syms {
                    prop_assert_ne!(dim_of_sym(*s), CONST_DIM);
                    prop_assert_eq!(sym_of_dim(&fx.ctx, dim_of_sym(*s)), Some(*s));
                }
                if !syms.iter().any(|s| dim_of_sym(*s) == other) {
                    prop_assert_eq!(sym_of_dim(&fx.ctx, other), None);
                }
                prop_assert_eq!(sym_of_dim(&fx.ctx, CONST_DIM), None);
                prop_assert_eq!(const_of_linterm(&const_linterm(k.clone())), Some(k));
                Ok(())
            })?;
        }

        #[test]
        fn const_of_linterm_iff_constant(v in vector_in(-1..3, qq())) {
            let only_const = v.iter().all(|(d, _)| d == CONST_DIM);
            prop_assert_eq!(const_of_linterm(&v), only_const.then(|| v.coeff(CONST_DIM)));
            prop_assert_eq!(linterm_size(&v), v.len());
        }

        /// Soundness: when a term is accepted as linear, its vector denotes
        /// the same value as the term in every model.
        #[test]
        fn linterm_of_preserves_value(t in term(), m in model()) {
            with_fixture(|fx| {
                let t = fx.term(&t);
                let m = fx.model(&m);
                if let Ok(v) = linterm_of(&fx.ctx, t) {
                    let value = evaluate_linterm(&fx.ctx, |s| const_value(&m, s), &v);
                    prop_assert_eq!(value, Some(fx.value(&m, t)));
                }
                Ok(())
            })?;
        }

        /// Completeness on affine terms: `c0 + sum c_i * x_i` is linear, with
        /// exactly those coefficients.
        #[test]
        fn linterm_of_affine_terms(c0 in qq(), cs in prop::collection::vec(qq(), 4)) {
            with_fixture(|fx| {
                let syms: Vec<Symbol<'_>> = fx.ints.iter().chain(&fx.reals).copied().collect();
                let mut summands = vec![fx.ctx.mk_real(c0.clone())];
                let mut expected = const_linterm(c0);
                for (s, c) in syms.iter().zip(&cs) {
                    let x = fx.arith_const(*s);
                    let c_term = fx.ctx.mk_real(c.clone());
                    summands.push(fx.ctx.mk_mul(&[c_term, x]));
                    expected.add_term(dim_of_sym(*s), c.clone());
                }
                let t = fx.ctx.mk_add(&summands);
                prop_assert_eq!(linterm_of(&fx.ctx, t), Ok(expected));
                Ok(())
            })?;
        }

        /// Completeness: every term built from symbols and constants by
        /// `+`, `-`, products with at most one non-constant factor, division
        /// by a nonzero constant, and `floor`/`mod` of constants is accepted,
        /// with a vector that denotes the term's value.
        #[test]
        fn linterm_of_accepts_linear_terms(t in lin_term(), m in model()) {
            with_fixture(|fx| {
                let t = build_lin(fx, &t);
                let m = fx.model(&m);
                let v = linterm_of(&fx.ctx, t);
                prop_assert!(v.is_ok());
                if let Ok(v) = v {
                    let value = evaluate_linterm(&fx.ctx, |s| const_value(&m, s), &v);
                    prop_assert_eq!(value, Some(fx.value(&m, t)));
                }
                Ok(())
            })?;
        }

        /// Division and `mod` by zero are not linear.
        #[test]
        fn division_by_zero_is_nonlinear(t in lin_term(), a in -9_i64..=9) {
            with_fixture(|fx| {
                let t = build_lin(fx, &t);
                let zero = fx.ctx.mk_zero();
                let div = fx.ctx.mk_div(t, zero);
                prop_assert_eq!(linterm_of(&fx.ctx, div), Err(Nonlinear));
                let a = fx.ctx.mk_int(a);
                let m = fx.ctx.mk_mod(a, zero, Rounding::Euclid)?;
                prop_assert_eq!(linterm_of(&fx.ctx, m), Err(Nonlinear));
                Ok(())
            })?;
        }

        /// A product of two (non-constant) symbols is not linear.
        #[test]
        fn products_of_symbols_are_nonlinear(i in 0_usize..2, j in 0_usize..2) {
            with_fixture(|fx| {
                let (Some(&x), Some(&y)) = (fx.ints.get(i), fx.reals.get(j)) else {
                    return Err(TestCaseError::fail("missing fixture symbols"));
                };
                let (x, y) = (fx.arith_const(x), fx.arith_const(y));
                let xy = fx.ctx.mk_mul(&[x, y]);
                prop_assert_eq!(linterm_of(&fx.ctx, xy), Err(Nonlinear));
                Ok(())
            })?;
        }

        /// `of_linterm` is a right inverse of `linterm_of` and preserves value.
        #[test]
        fn of_linterm_round_trips(c0 in qq(), cs in prop::collection::vec(qq(), 4), m in model()) {
            with_fixture(|fx| {
                let syms: Vec<Symbol<'_>> = fx.ints.iter().chain(&fx.reals).copied().collect();
                let v = syms
                    .iter()
                    .zip(&cs)
                    .fold(const_linterm(c0), |mut v, (s, c)| {
                        v.add_term(dim_of_sym(*s), c.clone());
                        v
                    });
                let Some(t) = of_linterm(&mut fx.ctx, &v) else {
                    return Err(TestCaseError::fail("of_linterm rejected arithmetic symbols"));
                };
                let m = fx.model(&m);
                let value = evaluate_linterm(&fx.ctx, |s| const_value(&m, s), &v);
                prop_assert_eq!(Some(fx.value(&m, t)), value);
                prop_assert_eq!(linterm_of(&fx.ctx, t), Ok(v));
                Ok(())
            })?;
        }

        /// `of_linterm` fails exactly when a non-constant coordinate is not an
        /// arithmetic symbol, and `evaluate_linterm` exactly when it is not a
        /// symbol at all.
        #[test]
        fn non_symbol_dimensions_are_rejected(v in vector_in(-3..9, qq())) {
            with_fixture(|fx| {
                let arith: Vec<Dim> = fx.ints.iter().chain(&fx.reals).map(|s| dim_of_sym(*s)).collect();
                let all: Vec<Dim> = fx.ctx.symbols_iter().map(dim_of_sym).collect();
                let within = |dims: &[Dim]| v.iter().all(|(d, _)| d == CONST_DIM || dims.contains(&d));
                prop_assert_eq!(of_linterm(&mut fx.ctx, &v).is_some(), within(&arith));
                prop_assert_eq!(evaluate_linterm(&fx.ctx, |_| QQ::one(), &v).is_some(), within(&all));
                Ok(())
            })?;
        }

        #[test]
        fn evaluate_affine_and_term_of_vec(v in vector_in(-1..5, qq())) {
            let interp = |d: Dim| QQ::of_i64(d.0 * 3 + 1);
            let expected = v.iter().fold(QQ::zero(), |acc, (d, c)| {
                let x = if d == CONST_DIM { QQ::one() } else { interp(d) };
                acc + c * &x
            });
            prop_assert_eq!(evaluate_affine(interp, &v), expected);

            with_fixture(|fx| {
                let t = term_of_vec(&mut fx.ctx, |ctx, d| ctx.mk_int(d.0 * 3 + 1), &v);
                let m = fx.model(&crate::syntax::testing::ModelR {
                    ints: vec![], reals: vec![], props: vec![], arrays: vec![], free: vec![],
                });
                let all = v.iter().fold(QQ::zero(), |acc, (d, c)| acc + c * &interp(d));
                prop_assert_eq!(fx.value(&m, t), all);
                Ok(())
            })?;
        }
    }
}
