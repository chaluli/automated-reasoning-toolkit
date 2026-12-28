//! Quantifier elimination by model-based projection.

use std::cell::RefCell;
use std::fmt;

use hashbrown::HashMap;

use super::{
    int_substitution, mbp_int_term, mbp_virtual_term, virtual_substitution, ProjectionError,
};
use crate::interpretation::EvalError;
use crate::smt::{self, SatResult, Solver};
use crate::syntax::transform::prenex;
use crate::syntax::{
    rewrite, substitute, substitute_map, ArithTerm, ArithTermView, Context, Expr, Formula,
    FormulaView, Quantifier, Symbol, SymbolMap, Typ,
};

/// An error from [`qe_mbp`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum QeError {
    /// The formula has free variables.
    NotClosed,
    /// A quantifier over arrays, which cannot be eliminated yet.
    Unsupported(String),
    /// A projection failed: typically, a quantified variable occurs in a
    /// nonlinear term.
    Projection(ProjectionError),
    /// The solver failed.
    Solver(smt::Error),
    /// The formula could not be evaluated in a model the solver gave.
    Eval(EvalError),
    /// A model the solver gave does not satisfy what the solver was asked
    /// to satisfy.
    BadModel,
    /// The solver answered `Unknown`, with its reason if it gave one.
    Unknown(Option<String>),
}

impl fmt::Display for QeError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::NotClosed => write!(f, "formula has free variables"),
            Self::Unsupported(what) => write!(f, "unsupported: {what}"),
            Self::Projection(e) => write!(f, "{e}"),
            Self::Solver(e) => write!(f, "{e}"),
            Self::Eval(e) => write!(f, "{e}"),
            Self::BadModel => write!(f, "the solver's model does not satisfy the formula"),
            Self::Unknown(Some(reason)) => write!(f, "solver answered unknown: {reason}"),
            Self::Unknown(None) => write!(f, "solver answered unknown"),
        }
    }
}

impl std::error::Error for QeError {}

impl From<ProjectionError> for QeError {
    fn from(e: ProjectionError) -> Self {
        Self::Projection(e)
    }
}

impl From<smt::Error> for QeError {
    fn from(e: smt::Error) -> Self {
        Self::Solver(e)
    }
}

impl From<EvalError> for QeError {
    fn from(e: EvalError) -> Self {
        Self::Eval(e)
    }
}

/// A quantifier-free formula equivalent to the closed formula `phi`,
/// modulo the formulas asserted in `solver` (which are left as they were).
///
/// Quantifiers are eliminated innermost first, after conversion to prenex
/// form. An existential real quantifier `exists x. psi` is replaced by the
/// disjunction of projections `psi[x := vt]` ([`virtual_substitution`]),
/// one for each model of `psi` not yet covered, with `vt` chosen by
/// [`mbp_virtual_term`]; finitely many virtual terms are possible, so this
/// terminates. Before that, each `floor(t)` with `x` in `t` is replaced by
/// a fresh `Int` constant `k`, with `k <= t < k + 1`, and those constants
/// are eliminated afterwards. An integer quantifier is the same with
/// [`mbp_int_term`] and [`int_substitution`], which handle `floor` of
/// terms that mix `x` with reals; their projections may have `floor`s of
/// terms over reals. A universal quantifier is the dual. A Boolean
/// quantifier is expanded. A quantifier whose variable does not occur is
/// dropped.
///
/// # Errors
///
/// Returns [`QeError::NotClosed`] if `phi` has free variables,
/// [`QeError::Unsupported`] if it quantifies over a type other than `Bool`,
/// `Int` or `Real` (such as an array), [`QeError::Projection`] if a
/// quantified variable occurs outside linear atoms (see
/// [`virtual_substitution`] and [`mbp_int_term`]), [`QeError::Solver`] if
/// the solver fails, [`QeError::Unknown`] if it answers `Unknown`, and
/// [`QeError::Eval`] or [`QeError::BadModel`] if a model it gives cannot be
/// evaluated or does not satisfy what it was asked to satisfy.
///
/// # Panics
///
/// Only if the prenex form of `phi` has more than `u32::MAX` quantifiers,
/// which does not fit in memory.
pub fn qe_mbp<'id>(
    ctx: &mut Context<'id>,
    solver: &mut impl Solver<'id>,
    phi: Formula<'id>,
) -> Result<Formula<'id>, QeError> {
    if !ctx.is_closed(phi) {
        return Err(QeError::NotClosed);
    }
    #[expect(
        clippy::expect_used,
        reason = "`phi` is closed, so its variables are bound and number fewer than the quantifiers of the result, which fit in memory"
    )]
    let phi = prenex(ctx, phi).expect("prenex of a closed formula");
    let (prefix, mut matrix) = open_prefix(ctx, phi);
    for (q, x) in prefix.into_iter().rev() {
        matrix = match q {
            Quantifier::Exists => exists(ctx, solver, x, matrix)?,
            Quantifier::Forall => {
                let negated = ctx.mk_not(matrix);
                let projected = exists(ctx, solver, x, negated)?;
                ctx.mk_not(projected)
            }
        };
    }
    Ok(matrix)
}

/// Split the prenex formula `phi` into its quantifier prefix (outermost
/// first) and its matrix, with each bound variable replaced by a fresh
/// constant.
fn open_prefix<'id>(
    ctx: &mut Context<'id>,
    phi: Formula<'id>,
) -> (Vec<(Quantifier, Symbol<'id>)>, Formula<'id>) {
    let mut prefix = Vec::new();
    let mut consts = Vec::new();
    let mut body = phi;
    while let FormulaView::Quantify(q, name, typ, inner) = ctx.view_formula(body) {
        let sym = ctx.mk_symbol(&name, Typ::from(typ));
        #[expect(clippy::expect_used, reason = "a fresh first-order symbol")]
        consts.push(ctx.mk_const(sym).expect("constant"));
        prefix.push((q, sym));
        body = inner;
    }
    // Variable `i` of the matrix is bound by the `i`-th binder from the
    // inside. `phi` is closed, so there are no others.
    let subst = |i: u32, _| {
        let j = consts.len().checked_sub(i as usize + 1);
        #[expect(clippy::expect_used, reason = "`phi` is closed")]
        j.and_then(|j| consts.get(j).copied())
            .expect("a bound variable")
    };
    #[expect(
        clippy::expect_used,
        reason = "each constant has its binder's type, and the matrix uses each variable at it"
    )]
    let matrix = substitute(ctx, &subst, body.into()).expect("well-typed substitution");
    let Expr::Formula(matrix) = matrix else {
        unreachable_formula()
    };
    (prefix, matrix)
}

#[expect(clippy::panic, reason = "unreachable: substitution preserves sorts")]
fn unreachable_formula() -> ! {
    panic!("substitution turned a formula into a term")
}

/// A quantifier-free formula equivalent to `exists x. phi`, for `phi`
/// quantifier-free and closed but for `x`.
fn exists<'id>(
    ctx: &mut Context<'id>,
    solver: &mut impl Solver<'id>,
    x: Symbol<'id>,
    phi: Formula<'id>,
) -> Result<Formula<'id>, QeError> {
    if !ctx.symbols(phi).contains(&x) {
        return Ok(phi);
    }
    match ctx.typ_symbol(x).clone() {
        Typ::Bool => {
            let mut cases = Vec::with_capacity(2);
            for value in [ctx.mk_true(), ctx.mk_false()] {
                let map = SymbolMap::from([(x, Expr::Formula(value))]);
                #[expect(clippy::expect_used, reason = "a Boolean for a Boolean constant")]
                let case = substitute_map(ctx, &map, phi.into()).expect("well-typed");
                let Expr::Formula(case) = case else {
                    unreachable_formula()
                };
                cases.push(case);
            }
            Ok(ctx.mk_or(&cases))
        }
        Typ::Int => {
            solver.push()?;
            let projected = project(ctx, solver, x, true, phi);
            solver.pop(1)?;
            projected
        }
        Typ::Real => {
            // `exists ks. exists x. purified`, with `x` in no `floor`.
            let (ks, purified) = purify(ctx, x, phi);
            solver.push()?;
            let projected = project(ctx, solver, x, false, purified);
            solver.pop(1)?;
            let mut result = projected?;
            for k in ks.into_iter().rev() {
                result = exists(ctx, solver, k, result)?;
            }
            Ok(result)
        }
        typ => Err(QeError::Unsupported(format!(
            "quantifier over {typ:?} ({})",
            ctx.show_symbol(x)
        ))),
    }
}

/// `phi` with each `floor(t)` whose argument mentions the `Real` constant
/// `x` replaced by a fresh `Int` constant `k`, in conjunction with
/// `k <= t < k + 1` for each: so `exists x. phi` is equivalent to
/// `exists ks. exists x. result`, in which `x` occurs in no `floor` (nor in
/// `mod`, whose arguments are `Int` terms). Inner floors are replaced
/// first, so their constants stand for them in the bounds of the floors
/// around them (and a floor that mentions `x` only through them is left).
fn purify<'id>(
    ctx: &mut Context<'id>,
    x: Symbol<'id>,
    phi: Formula<'id>,
) -> (Vec<Symbol<'id>>, Formula<'id>) {
    let floors: RefCell<HashMap<ArithTerm<'id>, (Symbol<'id>, ArithTerm<'id>)>> =
        RefCell::default();
    let order: RefCell<Vec<ArithTerm<'id>>> = RefCell::default();
    // Bottom-up: in `floor(a)`, the floors of `a` are already replaced.
    let up = |ctx: &mut Context<'id>, e: Expr<'id>| -> Expr<'id> {
        let Expr::ArithTerm(t) = e else { return e };
        let ArithTermView::Floor(a) = ctx.view_arith_term(t) else {
            return e;
        };
        if !ctx.symbols(a).contains(&x) {
            return e;
        }
        if let Some((_, k)) = floors.borrow().get(&t) {
            return (*k).into();
        }
        let k = ctx.mk_symbol("k", Typ::Int);
        #[expect(clippy::expect_used, reason = "a fresh `Int` constant")]
        let Expr::ArithTerm(kt) = ctx.mk_const(k).expect("a constant") else {
            return e;
        };
        floors.borrow_mut().insert(t, (k, a));
        order.borrow_mut().push(t);
        kt.into()
    };
    // The rewriter maps terms to terms of their sort, so it cannot fail.
    let Ok(Expr::Formula(body)) = rewrite(ctx, None, Some(&up), phi.into()) else {
        return (Vec::new(), phi);
    };
    let floors = floors.into_inner();
    let mut ks = Vec::new();
    let mut conjuncts = vec![body];
    for t in order.into_inner() {
        let Some(&(k, a)) = floors.get(&t) else {
            continue;
        };
        #[expect(clippy::expect_used, reason = "a fresh `Int` constant")]
        let Expr::ArithTerm(kt) = ctx.mk_const(k).expect("a constant") else {
            continue;
        };
        let one = ctx.mk_one();
        let k1 = ctx.mk_add(&[kt, one]);
        conjuncts.push(ctx.mk_leq(kt, a));
        conjuncts.push(ctx.mk_lt(a, k1));
        ks.push(k);
    }
    (ks, ctx.mk_and(&conjuncts))
}

/// The disjunction of model-based projections of `x` (an `Int` constant
/// if `int`, otherwise a `Real` one) from `phi`, enough to cover every model
/// of `phi` (and the solver's assertions).
fn project<'id>(
    ctx: &mut Context<'id>,
    solver: &mut impl Solver<'id>,
    x: Symbol<'id>,
    int: bool,
    phi: Formula<'id>,
) -> Result<Formula<'id>, QeError> {
    solver.add(ctx, &[phi])?;
    let mut disjuncts = Vec::new();
    loop {
        match solver.check(ctx, &[])? {
            SatResult::Sat => {}
            SatResult::Unsat => return Ok(ctx.mk_or(&disjuncts)),
            SatResult::Unknown => return Err(QeError::Unknown(solver.reason_unknown())),
        }
        let model = solver.model(ctx)?;
        let implicant = model
            .select_implicant(ctx, &[], phi)?
            .ok_or(QeError::BadModel)?;
        let psi = if int {
            let vt = mbp_int_term(ctx, &model, x, &implicant)?;
            int_substitution(ctx, x, &vt, phi)?
        } else {
            let vt = mbp_virtual_term(ctx, &model, x, &implicant)?;
            virtual_substitution(ctx, x, &vt, phi)?
        };
        // Blocking `psi` must exclude this model, or the loop would not
        // make progress.
        if !model.evaluate_formula(ctx, &[], psi)? {
            return Err(QeError::BadModel);
        }
        let block = ctx.mk_not(psi);
        solver.add(ctx, &[block])?;
        disjuncts.push(psi);
    }
}
