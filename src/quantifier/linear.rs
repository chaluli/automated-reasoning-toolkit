//! Linear constraints, and the model-guided linearisation of literals into
//! them.

use super::{value, ProjectionError};
use crate::interpretation::Interpretation;
use crate::linalg::affine::{
    dim_of_sym, dim_of_term, of_linterm, sym_of_dim, term_of_dim, CONST_DIM,
};
use crate::linalg::{Dim, QQVector};
use crate::num::{Rounding, QQ, ZZ};
use crate::syntax::traverse::{try_memo_dfs, Step};
use crate::syntax::{
    substitute_map, ArithCmp, ArithTerm, ArithTermView, Atom, Context, Expr, Formula, FormulaView,
    Symbol, SymbolMap, Typ, TypArith,
};

/// A linear constraint over affine vectors (see [`crate::linalg::affine`]).
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub enum Constraint {
    /// `v op 0`.
    Compare(ArithCmp, QQVector),
    /// `m | v`: `m` is positive and divides `v`, which is integer-valued
    /// wherever the constraints it came with hold.
    ///
    /// Vectors may have opaque coordinates for terms (see
    /// [`dim_of_term`](crate::linalg::affine::dim_of_term)), such as floor
    /// atoms.
    Divides(ZZ, QQVector),
}

/// `q`, which must be an integer.
///
/// # Errors
///
/// Returns [`ProjectionError::Mixed`] if `q` is not an integer.
pub(super) fn integer(q: &QQ) -> Result<ZZ, ProjectionError> {
    q.to_zz().ok_or(ProjectionError::Mixed)
}

/// The least common multiple of the denominators of `v`'s coefficients.
pub(super) fn denominators(v: &QQVector) -> ZZ {
    v.iter()
        .fold(ZZ::one(), |acc, (_, c)| acc.lcm(&c.denominator()))
}

/// Is the coordinate `dim` integer-valued: an `Int` symbol, or an `Int`
/// term (such as a floor atom)?
pub(super) fn integral_dim(ctx: &Context<'_>, dim: Dim) -> bool {
    match term_of_dim(ctx, dim) {
        Some(t) => ctx.arith_term_typ(t) == TypArith::Int,
        None => sym_of_dim(ctx, dim).is_some_and(|s| *ctx.typ_symbol(s) == Typ::Int),
    }
}

/// Is `v` integer-valued: integer coefficients over integer-valued
/// coordinates?
pub(super) fn integral(ctx: &Context<'_>, v: &QQVector) -> bool {
    v.iter()
        .all(|(dim, c)| c.is_integer() && (dim == CONST_DIM || integral_dim(ctx, dim)))
}

/// `v` split into its part over integer-valued coordinates and the rest
/// (with the constant).
fn split_integral(ctx: &Context<'_>, v: &QQVector) -> (QQVector, QQVector) {
    let mut integral = QQVector::zero();
    let mut rest = QQVector::zero();
    for (dim, c) in v.iter() {
        if dim != CONST_DIM && integral_dim(ctx, dim) {
            integral.add_term(dim, c.clone());
        } else {
            rest.add_term(dim, c.clone());
        }
    }
    (integral, rest)
}

/// `floor(v)` as an affine vector that equals it under constraints, added
/// to `side`, that hold in `model`.
///
/// Write `v = i + w`, with `i` the part over integer-valued coordinates and
/// `w` the rest. With `d` the common denominator of `i`'s coefficients,
/// `d*i` is an integer, with remainder `r` modulo `d` in `model`; given
/// `d | d*i - r`, `floor(v) = i - r/d + floor(w + r/d)`. What is left is a
/// constant if `w` is, and otherwise `n + floor(u)` for the integer `n` and
/// the `u` with constant part in `[0, 1)` that sum to `w + r/d`: the floor
/// atom `floor(u)` is an opaque coordinate (see
/// [`dim_of_term`](crate::linalg::affine::dim_of_term)) defined by
/// `floor(u) <= u < floor(u) + 1`, which is added to `side` too.
///
/// So a floor atom's argument is never over integer-valued coordinates, and
/// for given `v`, finitely many results are possible, whatever the model.
///
/// # Errors
///
/// Returns [`ProjectionError::Unbound`] if `model` lacks a value it needs,
/// and [`ProjectionError::Coordinate`] if `v` has a coordinate that is not
/// a symbol or term of `ctx`.
pub(super) fn floor_of<'id>(
    ctx: &mut Context<'id>,
    model: &Interpretation<'id>,
    v: &QQVector,
    side: &mut Vec<Constraint>,
) -> Result<QQVector, ProjectionError> {
    let (i, w) = split_integral(ctx, v);
    let d = denominators(&i);
    let scaled = i.scalar_mul(&QQ::of_zz(&d));
    let r = integer(&value(ctx, model, &scaled)?)?.modulo(&d, Rounding::Floor);
    let r_over_d = QQ::of_zz(&r) * QQ::of_zz(&d).inverse();
    if d != ZZ::one() {
        let mut dividend = scaled;
        dividend.add_term(CONST_DIM, -QQ::of_zz(&r));
        side.push(Constraint::Divides(d, dividend));
    }
    let mut floor = i;
    floor.add_term(CONST_DIM, -r_over_d.clone());
    let mut u = w;
    u.add_term(CONST_DIM, r_over_d);
    let (c, rest) = u.clone().pivot(CONST_DIM);
    let n = QQ::of_zz(&c.floor());
    if rest.is_zero() {
        floor.add_term(CONST_DIM, n);
        return Ok(floor);
    }
    u.add_term(CONST_DIM, -n.clone());
    let arg = of_linterm(ctx, &u).ok_or_else(|| ProjectionError::Coordinate {
        vector: format!("{u:?}"),
    })?;
    let atom = QQVector::of_term(dim_of_term(ctx.mk_floor(arg)), QQ::one());
    // `atom - u <= 0` and `u - atom - 1 < 0`.
    side.push(Constraint::Compare(ArithCmp::Leq, atom.clone() - &u));
    let mut above = u - &atom;
    above.add_term(CONST_DIM, -QQ::one());
    side.push(Constraint::Compare(ArithCmp::Lt, above));
    floor.add_term(CONST_DIM, n);
    Ok(floor + atom)
}

/// `constraints` with the term `s` for the constant `x`, which hold in
/// `model` if `constraints` hold in `model` with `x` at `s`'s value. The
/// coordinate of `x` is replaced by `s`, and each opaque coordinate whose
/// term mentions `x` by the linearisation of the term with `s` for `x`
/// (whose side constraints are added).
///
/// `s` must not mention `x`.
///
/// # Errors
///
/// Returns [`ProjectionError::Nonlinear`] (naming `x`) if a term that
/// mentions `x` is not linear (see [`linearize_literal`]),
/// [`ProjectionError::Unbound`] if `model` lacks a value it needs,
/// [`ProjectionError::Mixed`] if a term that must be integer-valued has a
/// value that is not an integer, and [`ProjectionError::Coordinate`] if
/// `s` has a coordinate that is not a symbol or term of `ctx`.
pub(super) fn substitute<'id>(
    ctx: &mut Context<'id>,
    model: &Interpretation<'id>,
    x: Symbol<'id>,
    s: &QQVector,
    constraints: Vec<Constraint>,
) -> Result<Vec<Constraint>, ProjectionError> {
    let dim = dim_of_sym(x);
    // The replacement of each coordinate that changes.
    let mut replace: Vec<(Dim, QQVector)> = vec![(dim, s.clone())];
    let mut side = Vec::new();
    let mut x_term = None;
    let dims: Vec<Dim> = constraints
        .iter()
        .flat_map(|c| c.vector().iter().map(|(d, _)| d))
        .collect();
    for d in dims {
        let Some(t) = term_of_dim(ctx, d) else {
            continue;
        };
        if replace.iter().any(|(e, _)| *e == d) || !ctx.symbols(t).contains(&x) {
            continue;
        }
        let x_term = match x_term {
            Some(t) => t,
            None => *x_term.insert(replacement_term(ctx, x, s)?),
        };
        let map = SymbolMap::from([(x, Expr::ArithTerm(x_term))]);
        let Ok(Expr::ArithTerm(t)) = substitute_map(ctx, &map, t.into()) else {
            return Err(ProjectionError::Nonlinear {
                symbol: ctx.show_symbol(x).to_string(),
            });
        };
        let mut lin = Linearizer {
            ctx,
            model,
            blame: Some(x),
            literal: None,
            side: Vec::new(),
        };
        let v = lin.linearize(t)?;
        side.append(&mut lin.side);
        replace.push((d, v));
    }
    let at = |v: QQVector| {
        replace.iter().fold(v, |v, (d, r)| {
            let (a, rest) = v.pivot(*d);
            rest + r.scalar_mul(&a)
        })
    };
    Ok(side
        .into_iter()
        .chain(constraints)
        .map(|c| match c {
            Constraint::Compare(op, v) => Constraint::Compare(op, at(v)),
            Constraint::Divides(m, v) => Constraint::Divides(m, at(v)),
        })
        .collect())
}

/// `s` as a term to substitute for `x`: floored if `x` is an `Int` and `s`
/// is not (which changes nothing where `s` is an integer).
fn replacement_term<'id>(
    ctx: &mut Context<'id>,
    x: Symbol<'id>,
    s: &QQVector,
) -> Result<ArithTerm<'id>, ProjectionError> {
    let t = of_linterm(ctx, s).ok_or_else(|| ProjectionError::Coordinate {
        vector: format!("{s:?}"),
    })?;
    Ok(
        if *ctx.typ_symbol(x) == Typ::Int && ctx.arith_term_typ(t) != TypArith::Int {
            ctx.mk_floor(t)
        } else {
            t
        },
    )
}

impl Constraint {
    /// The vector this constraint constrains.
    #[must_use]
    pub fn vector(&self) -> &QQVector {
        match self {
            Self::Compare(_, v) | Self::Divides(_, v) => v,
        }
    }

    /// This constraint on `f` of its vector.
    pub(super) fn map(&self, f: impl FnOnce(&QQVector) -> QQVector) -> Self {
        match self {
            Self::Compare(op, v) => Self::Compare(*op, f(v)),
            Self::Divides(m, v) => Self::Divides(m.clone(), f(v)),
        }
    }
}

/// Linearisation of terms guided by a model: `floor` and `mod` by a
/// constant are replaced by linear terms that equal them under constraints
/// that hold in the model (see [`floor_of`]), which are collected in
/// `side`.
struct Linearizer<'a, 'id> {
    ctx: &'a mut Context<'id>,
    model: &'a Interpretation<'id>,
    /// The symbol to name in errors, or `None` to name the literal.
    blame: Option<Symbol<'id>>,
    /// The literal being linearised.
    literal: Option<Formula<'id>>,
    side: Vec<Constraint>,
}

/// How a node's vector is computed from its children's.
enum Op {
    Add,
    Mul,
    Div,
    Mod,
    Floor,
    Neg,
}

impl<'id> Linearizer<'_, 'id> {
    fn nonlinear(&self) -> ProjectionError {
        match (self.blame, self.literal) {
            (Some(x), _) => ProjectionError::Nonlinear {
                symbol: self.ctx.show_symbol(x).to_string(),
            },
            (None, literal) => ProjectionError::NonlinearLiteral {
                literal: literal.map_or_else(String::new, |l| self.ctx.display(l).to_string()),
            },
        }
    }

    fn linearize(&mut self, term: ArithTerm<'id>) -> Result<QQVector, ProjectionError> {
        try_memo_dfs(
            self,
            term,
            |lin, &t| {
                Ok(match lin.ctx.view_arith_term(t) {
                    ArithTermView::Real(q) => Step::Done(QQVector::of_term(CONST_DIM, q)),
                    ArithTermView::App(sym, args) if args.is_empty() => {
                        Step::Done(QQVector::of_term(dim_of_sym(sym), QQ::one()))
                    }
                    ArithTermView::App(..)
                    | ArithTermView::Var(..)
                    | ArithTermView::Select(..)
                    | ArithTermView::Ite(..) => return Err(lin.nonlinear()),
                    ArithTermView::Add(ts) => Step::Children(ts, Op::Add),
                    ArithTermView::Mul(ts) => Step::Children(ts, Op::Mul),
                    ArithTermView::Div(a, b) => Step::Children(vec![a, b], Op::Div),
                    ArithTermView::Mod(a, b) => Step::Children(vec![a, b], Op::Mod),
                    ArithTermView::Floor(a) => Step::Children(vec![a], Op::Floor),
                    ArithTermView::Neg(a) => Step::Children(vec![a], Op::Neg),
                })
            },
            |lin, op, vs: Vec<QQVector>| lin.combine(op, &vs),
        )
    }

    fn constant(&self, v: &QQVector) -> Result<QQ, ProjectionError> {
        let (k, rest) = v.clone().pivot(CONST_DIM);
        if rest.is_zero() {
            Ok(k)
        } else {
            Err(self.nonlinear())
        }
    }

    fn combine(&mut self, op: Op, vs: &[QQVector]) -> Result<QQVector, ProjectionError> {
        match (op, vs) {
            (Op::Add, _) => Ok(vs.iter().fold(QQVector::zero(), |acc, v| acc + v)),
            (Op::Mul, _) => {
                let mut product = QQVector::of_term(CONST_DIM, QQ::one());
                for v in vs {
                    product = if let Ok(k) = self.constant(&product) {
                        v.scalar_mul(&k)
                    } else {
                        product.scalar_mul(&self.constant(v)?)
                    };
                }
                Ok(product)
            }
            (Op::Div, [a, b]) => {
                let Some(k) = self.constant(b)?.checked_inverse() else {
                    return Err(self.nonlinear());
                };
                Ok(a.scalar_mul(&k))
            }
            (Op::Neg, [a]) => Ok(-a),
            (Op::Floor, [a]) => self.floor(a),
            (Op::Mod, [a, b]) => {
                let m = integer(&self.constant(b)?)?.abs();
                if m.is_zero() {
                    return Err(self.nonlinear());
                }
                // `a` is an `Int` term: `mod(a, m)` is its remainder `c` in
                // the model, given `m | a - c`.
                let c = integer(&value(self.ctx, self.model, a)?)?.modulo(&m, Rounding::Floor);
                let c = QQ::of_zz(&c);
                let mut rest = a.clone();
                rest.add_term(CONST_DIM, -c.clone());
                self.side.push(Constraint::Divides(m, rest));
                Ok(QQVector::of_term(CONST_DIM, c))
            }
            // Unreachable: each operator is given its arity's children.
            _ => Err(self.nonlinear()),
        }
    }

    fn floor(&mut self, v: &QQVector) -> Result<QQVector, ProjectionError> {
        floor_of(self.ctx, self.model, v, &mut self.side)
    }

    /// Add the constraints the literal `lit` (true in the model) gives.
    fn literal(&mut self, lit: Formula<'id>) -> Result<(), ProjectionError> {
        self.literal = Some(lit);
        let (negated, atom) = match self.ctx.view_formula(lit) {
            FormulaView::Not(g) => (true, g),
            _ => (false, lit),
        };
        let FormulaView::Atom(Atom::Arith(op, s, t)) = self.ctx.view_formula(atom) else {
            return Err(self.nonlinear());
        };
        let v = self.linearize(s)? - self.linearize(t)?;
        let val = value(self.ctx, self.model, &v)?;
        let (op, v) = if negated {
            match op {
                ArithCmp::Leq => (ArithCmp::Lt, -v),
                ArithCmp::Lt => (ArithCmp::Leq, -v),
                ArithCmp::Eq if val.is_negative() => (ArithCmp::Lt, v),
                ArithCmp::Eq => (ArithCmp::Lt, -v),
            }
        } else {
            (op, v)
        };
        let val = value(self.ctx, self.model, &v)?;
        let holds = match op {
            ArithCmp::Eq => val.is_zero(),
            ArithCmp::Leq => !val.is_positive(),
            ArithCmp::Lt => val.is_negative(),
        };
        if !holds {
            return Err(ProjectionError::Unsatisfied);
        }
        self.side.push(Constraint::Compare(op, v));
        Ok(())
    }
}

/// Add to `out` the linear constraints of the literal `lit` (an arithmetic
/// atom or its negation), which must hold in `model`: `lit` itself, with
/// `floor` and `mod` by constants replaced by linear terms (see
/// [`floor_of`]), and the constraints under which they are equal (which
/// hold in `model`). The constraints imply `lit`.
///
/// # Errors
///
/// Returns [`ProjectionError::Nonlinear`] naming `blame` if given, and
/// otherwise [`ProjectionError::NonlinearLiteral`] naming `lit`, if `lit`
/// is not a linear arithmetic literal; [`ProjectionError::Unsatisfied`] if
/// it does not hold in `model`; [`ProjectionError::Unbound`] if `model`
/// lacks a value it needs; and [`ProjectionError::Mixed`] if a term that
/// must be integer-valued (the argument or divisor of a `mod`) has a value
/// that is not an integer.
pub(super) fn linearize_literal<'id>(
    ctx: &mut Context<'id>,
    model: &Interpretation<'id>,
    blame: Option<Symbol<'id>>,
    lit: Formula<'id>,
    out: &mut Vec<Constraint>,
) -> Result<(), ProjectionError> {
    let mut lin = Linearizer {
        ctx,
        model,
        blame,
        literal: None,
        side: Vec::new(),
    };
    lin.literal(lit)?;
    out.append(&mut lin.side);
    Ok(())
}
