//! Substitution and generic rewriting.
//!
//! All operations here are memoised (see [`super::traverse`]), so they run
//! in time linear in the size of the expression DAG rather than its tree
//! unfolding.

use std::cell::RefCell;
use std::convert::Infallible;
use std::fmt;

use hashbrown::HashSet;

use super::context::Context;
use super::expr::{Expr, ExprId, Formula, SExprNode};
use super::symbol::{Symbol, SymbolMap};
use super::traverse::{map_with_depth, rebuild, try_memo_dfs, Step};
use super::types::{is_subtype, TypFo};
use super::vars::VarTypeError;

/// A rewriter for [`rewrite`]: maps an expression to its replacement,
/// possibly building new expressions in the context.
pub type Rewriter<'a, 'id> = dyn Fn(&mut Context<'id>, Expr<'id>) -> Expr<'id> + 'a;

// ---------------------------------------------------------------------------
// De Bruijn index shifting
// ---------------------------------------------------------------------------

/// Shift up by `by` every free de Bruijn variable of `id` whose index is at
/// least `at`; variables below `at` are unchanged.
///
/// With `at = 0` this moves an expression under `by` additional binders
/// without capturing its free variables. With `at > 0` it inserts `by`
/// binders between the innermost `at` enclosing binders and the rest.
///
/// # Errors
///
/// Returns [`IndexOverflow`] if an index would exceed `u32::MAX` (wrapping
/// would silently capture the variable).
pub(crate) fn shift_vars<'id>(
    ctx: &mut Context<'id>,
    at: u32,
    by: u32,
    id: ExprId,
) -> Result<ExprId, IndexOverflow> {
    if by == 0 {
        return Ok(id);
    }
    map_with_depth(
        ctx,
        id,
        &mut |ctx, depth, id| {
            Ok(match *ctx.node(id) {
                // Closed subexpressions are unchanged.
                _ if ctx.id_vars(id).is_empty() => Some(id),
                SExprNode::Var(v, typ) if v >= depth.saturating_add(at) => {
                    let shifted = v.checked_add(by).ok_or(IndexOverflow)?;
                    Some(ctx.intern_node(SExprNode::Var(shifted, typ)))
                }
                SExprNode::Var(..) => Some(id),
                _ => None,
            })
        },
        &mut |_, _| Ok(()),
    )
}

/// Error returned when moving an expression under binders would take a
/// free de Bruijn variable's index past `u32::MAX`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct IndexOverflow;

impl fmt::Display for IndexOverflow {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "a de Bruijn index would exceed u32::MAX")
    }
}

impl std::error::Error for IndexOverflow {}

// ---------------------------------------------------------------------------
// Substitution
// ---------------------------------------------------------------------------

/// Error returned by substitution: a replacement's type is not a subtype of
/// the type of what it replaces (`Int` may replace `Real`, but not the
/// reverse), or the result uses a free variable at two types.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum SubstError {
    /// The replacement for free variable `index` has type `found`, but the
    /// variable has type `expected`.
    Var {
        /// The variable's de Bruijn index, relative to the substituted
        /// expression.
        index: u32,
        /// The variable's type.
        expected: TypFo,
        /// The replacement's type.
        found: TypFo,
    },
    /// The replacement for the constant `symbol` has type `found`, but the
    /// constant has type `expected`.
    Const {
        /// The constant's display name.
        symbol: String,
        /// The constant's type.
        expected: TypFo,
        /// The replacement's type.
        found: TypFo,
    },
    /// The result uses a free variable at two different types (for
    /// example, two replacements contain the same variable at different
    /// types).
    Vars(VarTypeError),
    /// Moving a replacement under the binders above what it replaces would
    /// take one of its free variables' indices past `u32::MAX`.
    Overflow(IndexOverflow),
}

impl From<IndexOverflow> for SubstError {
    fn from(e: IndexOverflow) -> Self {
        Self::Overflow(e)
    }
}

impl fmt::Display for SubstError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            SubstError::Var {
                index,
                expected,
                found,
            } => write!(
                f,
                "replacement for variable #{index} has type {found}, expected {expected}"
            ),
            SubstError::Const {
                symbol,
                expected,
                found,
            } => write!(
                f,
                "replacement for constant `{symbol}` has type {found}, expected {expected}"
            ),
            SubstError::Vars(e) => write!(f, "substitution result is ill-typed: {e}"),
            SubstError::Overflow(e) => write!(f, "substitution failed: {e}"),
        }
    }
}

impl std::error::Error for SubstError {}

/// Fail if the rebuilt node `id` uses a free variable at two types.
fn check_vars_of<'id>(ctx: &Context<'id>, id: ExprId) -> Result<(), SubstError> {
    ctx.check_vars(ctx.id_to_expr_pub(id))
        .map_err(SubstError::Vars)
}

/// Check that `replacement` may replace `occurrence`, an occurrence of the
/// constant `sym`.
fn check_const<'id>(
    ctx: &Context<'id>,
    sym: Symbol<'id>,
    occurrence: ExprId,
    replacement: Expr<'id>,
) -> Result<(), SubstError> {
    let expected = ctx.expr_typ(ctx.id_to_expr_pub(occurrence));
    let found = ctx.expr_typ(replacement);
    if is_subtype(found, expected) {
        Ok(())
    } else {
        Err(SubstError::Const {
            symbol: ctx.show_symbol(sym).to_string(),
            expected,
            found,
        })
    }
}

/// Renumber the free de Bruijn variables of `id`: free variable `i`
/// becomes `rename(i)`. Bound variables are unchanged.
///
/// `rename` must not map two free variables of `id` used at different
/// types to the same index, nor any free variable to an index above the
/// largest free variable of `id` (or above 1, for [`swap_innermost_vars`]). Used to drop a binder whose variable does not
/// occur (`|i| i - 1`, given that variable 0 is not free) and to swap two
/// adjacent binders.
pub(crate) fn rename_vars<'id>(
    ctx: &mut Context<'id>,
    id: ExprId,
    rename: impl Fn(u32) -> u32,
) -> ExprId {
    let renamed = map_with_depth(
        ctx,
        id,
        &mut |ctx, depth, id| {
            Ok::<_, Infallible>(match *ctx.node(id) {
                _ if ctx.id_vars(id).is_empty() => Some(id),
                SExprNode::Var(v, typ) if v >= depth => {
                    #[expect(
                        clippy::expect_used,
                        reason = "`rename` maps no free variable above the largest, and `depth` binders fit in a context"
                    )]
                    let index = rename(v - depth)
                        .checked_add(depth)
                        .expect("de Bruijn index overflow");
                    Some(ctx.intern_node(SExprNode::Var(index, typ)))
                }
                SExprNode::Var(..) => Some(id),
                _ => None,
            })
        },
        &mut |_, _| Ok(()),
    );
    let Ok(renamed) = renamed;
    renamed
}

/// Swap de Bruijn variables 0 and 1 of `id`: the variables of the two
/// innermost binders around it, so that the binders can be swapped.
pub(crate) fn swap_innermost_vars<'id>(ctx: &mut Context<'id>, id: ExprId) -> ExprId {
    rename_vars(ctx, id, |i| match i {
        0 => 1,
        1 => 0,
        i => i,
    })
}

/// [`rewrite`] for a formula, with only an `up` rewriter that must give an
/// equivalent formula for each formula, of a subtype for each term, and no
/// new free variables (so rewriting cannot fail).
pub(crate) fn rewrite_formula<'id>(
    ctx: &mut Context<'id>,
    up: &Rewriter<'_, 'id>,
    formula: Formula<'id>,
) -> Formula<'id> {
    match rewrite(ctx, None, Some(up), formula.into()) {
        Ok(Expr::Formula(f)) => f,
        // Unreachable, given what `up` must do.
        _ => formula,
    }
}

/// Replace each free de Bruijn variable `i` of type `typ` with `subst(i, typ)`.
///
/// Capture is avoided by shifting the substituted expression under binders.
/// `subst` must be deterministic: results are memoised. Stops at the first
/// error, without calling `subst` again.
///
/// # Errors
///
/// Returns [`SubstError::Var`] if a replacement that is used has a type that
/// is not a subtype of the variable's, [`SubstError::Vars`] if the result
/// uses a free variable at two types, and [`SubstError::Overflow`] if
/// moving a replacement under binders would take one of its free
/// variables' indices past `u32::MAX`.
///
pub fn substitute<'id, F>(
    ctx: &mut Context<'id>,
    subst: &F,
    expr: Expr<'id>,
) -> Result<Expr<'id>, SubstError>
where
    F: Fn(u32, TypFo) -> Expr<'id>,
{
    let id = map_with_depth(
        ctx,
        expr.id(),
        &mut |ctx, depth, id| match *ctx.node(id) {
            // Closed subexpressions have no variables to replace.
            _ if ctx.id_vars(id).is_empty() => Ok(Some(id)),
            SExprNode::Var(v, expected) if v >= depth => {
                let index = v - depth;
                let replacement = subst(index, expected);
                let found = ctx.expr_typ(replacement);
                if !is_subtype(found, expected) {
                    return Err(SubstError::Var {
                        index,
                        expected,
                        found,
                    });
                }
                Ok(Some(shift_vars(ctx, 0, depth, replacement.id())?))
            }
            SExprNode::Var(..) => Ok(Some(id)),
            _ => Ok(None),
        },
        &mut check_vars_of,
    )?;
    Ok(ctx.id_to_expr_pub(id))
}

/// Replace each occurrence of a constant symbol `s` (nullary application) with `subst(s)`.
///
/// Function applications (non-nullary) are not replaced, though their
/// arguments are. Capture is avoided. `subst` must be deterministic: results
/// are memoised. Stops at the first error, without calling `subst` again.
///
/// # Errors
///
/// Returns [`SubstError::Const`] if a replacement that is used has a type
/// that is not a subtype of the constant's, [`SubstError::Vars`] if the
/// result uses a free variable at two types, and [`SubstError::Overflow`]
/// if moving a replacement under binders would take one of its free
/// variables' indices past `u32::MAX`.
///
pub fn substitute_const<'id, F>(
    ctx: &mut Context<'id>,
    subst: &F,
    expr: Expr<'id>,
) -> Result<Expr<'id>, SubstError>
where
    F: Fn(Symbol<'id>) -> Expr<'id>,
{
    let id = map_with_depth(
        ctx,
        expr.id(),
        &mut |ctx, depth, id| match ctx.node(id) {
            SExprNode::App(sym, args) if args.is_empty() => {
                let sym = *sym;
                let replacement = subst(sym);
                check_const(ctx, sym, id, replacement)?;
                Ok(Some(shift_vars(ctx, 0, depth, replacement.id())?))
            }
            _ => Ok(None),
        },
        &mut check_vars_of,
    )?;
    Ok(ctx.id_to_expr_pub(id))
}

/// Replace each constant symbol in `map`'s domain with the corresponding
/// expression.
///
/// Symbols not in the map are left unchanged. Capture is avoided. Stops at
/// the first error.
///
/// # Errors
///
/// Returns [`SubstError::Const`] if a replacement that is used has a type
/// that is not a subtype of the constant's, [`SubstError::Vars`] if the
/// result uses a free variable at two types, and [`SubstError::Overflow`]
/// if moving a replacement under binders would take one of its free
/// variables' indices past `u32::MAX`.
///
pub fn substitute_map<'id>(
    ctx: &mut Context<'id>,
    map: &SymbolMap<'id, Expr<'id>>,
    expr: Expr<'id>,
) -> Result<Expr<'id>, SubstError> {
    let id = map_with_depth(
        ctx,
        expr.id(),
        &mut |ctx, depth, id| match ctx.node(id) {
            SExprNode::App(sym, args) if args.is_empty() => Ok(Some(match map.get(sym) {
                Some(replacement) => {
                    check_const(ctx, *sym, id, *replacement)?;
                    shift_vars(ctx, 0, depth, replacement.id())?
                }
                None => id,
            })),
            _ => Ok(None),
        },
        &mut check_vars_of,
    )?;
    Ok(ctx.id_to_expr_pub(id))
}

// ---------------------------------------------------------------------------
// Rewrite
// ---------------------------------------------------------------------------

/// Error returned by [`rewrite`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RewriteError {
    /// A rewriter replaced an expression of type `expected` with one of type
    /// `found`, which is not a subtype of it.
    Type {
        /// The type of the rewriter's input.
        expected: TypFo,
        /// The type of its result.
        found: TypFo,
    },
    /// Rewriting an expression reached that same expression again, because
    /// `down` returned an expression containing its input.
    Cycle,
    /// A rewriter's result has free variable `index` (relative to the
    /// rewritten subexpression), which its input does not have at the same
    /// type.
    NewFreeVar {
        /// The new variable's de Bruijn index, relative to the rewritten
        /// subexpression.
        index: u32,
    },
}

impl fmt::Display for RewriteError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            RewriteError::Type { expected, found } => write!(
                f,
                "rewriter replaced an expression of type {expected} with one of type {found}"
            ),
            RewriteError::Cycle => {
                write!(f, "rewriter returned an expression containing its input")
            }
            RewriteError::NewFreeVar { index } => write!(
                f,
                "rewriter introduced free variable #{index}, which its input does not have"
            ),
        }
    }
}

impl std::error::Error for RewriteError {}

/// Rewrite an expression by applying transformations on the way down and/or up the tree.
///
/// - `down` is applied to each node before its children are rewritten. Its
///   result's children are then rewritten in turn, so `down` must not return
///   an expression that contains its input (other than the input itself).
///   A `down` that keeps
///   producing new expressions forever is not detected and does not
///   terminate.
/// - `up` is applied to each node after its children have been rewritten.
///   Its result is not rewritten further.
///
/// Rewriters see each subexpression out of context: its free de Bruijn
/// variables are relative to its own position, and results are memoised per
/// subexpression regardless of how many binders enclose it. So a rewriter
/// must not introduce free variables (they would be captured by whatever
/// binders enclose the position): each free variable of its result must be
/// a free variable of its input, at the same type. Use [`substitute`] to
/// introduce variables.
///
/// Both functions must be deterministic: results are memoised per node.
/// Rewriting stops at the first error: neither function is called again.
/// Each must return an expression whose type is a subtype of its input's
/// (`Int` may replace `Real`, but not the reverse).
///
/// # Errors
///
/// Returns [`RewriteError::Type`] if a rewriter's result has a type that is
/// not a subtype of its input's, [`RewriteError::NewFreeVar`] if it has a
/// free variable its input does not have at the same type, and
/// [`RewriteError::Cycle`] if `down` returns an expression that contains its
/// input (other than the input itself).
pub fn rewrite<'id>(
    ctx: &mut Context<'id>,
    down: Option<&Rewriter<'_, 'id>>,
    up: Option<&Rewriter<'_, 'id>>,
    expr: Expr<'id>,
) -> Result<Expr<'id>, RewriteError> {
    let apply = |ctx: &mut Context<'id>, f: Option<&Rewriter<'_, 'id>>, id: ExprId| match f {
        Some(f) => {
            let input = ctx.id_to_expr_pub(id);
            let output = f(ctx, input);
            let (expected, found) = (ctx.expr_typ(input), ctx.expr_typ(output));
            if !is_subtype(found, expected) {
                return Err(RewriteError::Type { expected, found });
            }
            if let Some(index) = ctx.new_free_var(output.id(), id) {
                return Err(RewriteError::NewFreeVar { index });
            }
            Ok(output.id())
        }
        None => Ok(id),
    };
    // Nodes whose children are being rewritten. Reaching one again means
    // the rewrite would never finish.
    let in_progress: RefCell<HashSet<ExprId>> = RefCell::new(HashSet::new());
    let id = try_memo_dfs(
        ctx,
        expr.id(),
        |ctx, &id: &ExprId| {
            if in_progress.borrow().contains(&id) {
                return Err(RewriteError::Cycle);
            }
            let down_id = apply(ctx, down, id)?;
            let node = ctx.node(down_id).clone();
            let mut children = Vec::new();
            node.for_each_child(|c| children.push(c));
            in_progress.borrow_mut().insert(id);
            Ok(Step::Children(children, (id, node)))
        },
        |ctx, (id, node), values| {
            in_progress.borrow_mut().remove(&id);
            let rebuilt = rebuild(ctx, node, values);
            apply(ctx, up, rebuilt)
        },
    )?;
    Ok(ctx.id_to_expr_pub(id))
}

#[cfg(test)]
mod tests {
    use proptest::prelude::*;

    use super::*;
    use crate::syntax::testing::{
        arith, formula, model, term, with_fixture, Fixture, FREE_TYPS, MAX_VAR,
    };
    use crate::syntax::types::is_subtype;
    use crate::syntax::{ArithTerm, SymbolSet, Typ};

    /// Every node in the context is well-sorted: each can be viewed and
    /// printed without panicking. (A failed rewrite or substitution must
    /// not leave ill-sorted nodes behind.)
    fn all_nodes_printable(ctx: &Context<'_>) {
        for i in 0..ctx.stats().0 {
            #[expect(
                clippy::cast_possible_truncation,
                reason = "contexts hold at most u32::MAX nodes"
            )]
            let e = ctx.id_to_expr_pub(ExprId(i as u32));
            let _ = ctx.display(e).to_string();
        }
    }

    /// Lift an error into a test failure.
    fn fail(e: impl std::fmt::Display) -> TestCaseError {
        TestCaseError::fail(e.to_string())
    }

    proptest! {
        /// Substituting a variable whose index is near `u32::MAX` under `d`
        /// binders fails exactly when its shifted index would not fit, and
        /// otherwise leaves it free at its own index.
        #[test]
        fn substitution_overflows_exactly_past_u32_max(
            d in 0..4_u32,
            index in (u32::MAX - 5)..=u32::MAX,
            by_const in any::<bool>(),
        ) {
            Context::scope(|mut ctx| {
                // `exists^d. p`, where `p` is free variable 0 or the
                // constant `c`, to be replaced by variable `index`.
                let c = ctx.mk_symbol("c", Typ::Bool);
                let (p, replacement) = if by_const {
                    (ctx.mk_const(c).map_err(fail)?, ctx.mk_var(index, TypFo::Bool))
                } else {
                    (ctx.mk_var(d, TypFo::Bool), ctx.mk_var(index, TypFo::Bool))
                };
                let Expr::Formula(mut phi) = p else {
                    return Err(TestCaseError::fail("not a formula"));
                };
                for _ in 0..d {
                    phi = ctx.mk_exists("x", TypFo::Bool, phi).map_err(fail)?;
                }
                let result = if by_const {
                    substitute_const(&mut ctx, &|_| replacement, phi.into())
                } else {
                    // Only variable 0 is free.
                    substitute(&mut ctx, &|_, _| replacement, phi.into())
                };
                match result {
                    Ok(e) => {
                        prop_assert!(index.checked_add(d).is_some());
                        let free = ctx.free_vars(e).map_err(fail)?;
                        prop_assert_eq!(free.into_iter().collect::<Vec<_>>(), vec![(index, TypFo::Bool)]);
                    }
                    Err(e) => {
                        prop_assert!(index.checked_add(d).is_none());
                        prop_assert_eq!(e, SubstError::Overflow(IndexOverflow));
                    }
                }
                Ok(())
            })?;
        }

        /// Substitution lemma: `phi[sigma]` holds in `m` iff `phi` holds in
        /// `m` updated so that each free variable `i` takes the value of
        /// `sigma(i)` in `m`. Replacements may mention free variables, so this
        /// also checks that substitution under binders avoids capture.
        #[test]
        fn substitute_lemma(
            phi in formula(),
            rep_terms in prop::collection::vec(term(), MAX_VAR as usize),
            rep_formula in formula(),
            m in model(),
        ) {
            with_fixture(|fx| {
                let phi = fx.formula(&phi);
                // Each replacement has its variable's type: Int variables get
                // Int terms, and the Bool variable gets a formula.
                let reps: Vec<Expr<'_>> = FREE_TYPS
                    .iter()
                    .zip(&rep_terms)
                    .map(|(typ, r)| match typ {
                        TypFo::Int => fx.int_term(r).into(),
                        TypFo::Bool => fx.formula(&rep_formula).into(),
                        TypFo::Real | TypFo::Arr => fx.term(r).into(),
                    })
                    .collect();
                let m = fx.model(&m);

                // Generated formulas only have free indices below MAX_VAR, all
                // covered by `reps`.
                let fallback = fx.ctx.mk_zero();
                let sigma = |i: u32, _| reps.get(i as usize).copied().unwrap_or(fallback.into());
                let result = substitute(&mut fx.ctx, &sigma, phi.into())?;

                let mut m_sigma = m.clone();
                m_sigma.free = reps.iter().map(|r| fx.eval(&m, *r)).collect();
                prop_assert_eq!(
                    fx.holds(&m, crate::syntax::testing::as_formula(result)),
                    fx.holds(&m_sigma, phi)
                );
                Ok(())
            })?;
        }

        /// Constant substitution lemma: `phi[k := t]` holds in `m` iff `phi`
        /// holds in `m` with `k` set to the value of `t` in `m`.
        #[test]
        fn substitute_const_lemma(phi in formula(), t in term(), m in model()) {
            with_fixture(|fx| {
                let phi = fx.formula(&phi);
                // `k` is Int, so its replacement must be too.
                let t = fx.term(&t);
                let t = fx.floor_if_real(t);
                let m = fx.model(&m);
                let Some(&k) = fx.ints.first() else {
                    return Err(TestCaseError::fail("fixture has no integer symbols"));
                };
                // Every other constant is mapped to itself.
                let syms: Vec<Symbol<'_>> = fx.all_symbols();
                let consts: Vec<(Symbol<'_>, Expr<'_>)> = syms.iter().map(|s| (*s, fx.constant(*s))).collect();
                let subst = |s| {
                    match consts.iter().find(|(c, _)| *c == s && s != k) {
                        Some((_, e)) => *e,
                        None => t.into(),
                    }
                };
                let result = substitute_const(&mut fx.ctx, &subst, phi.into())?;

                let mut m_k = m.clone();
                m_k.set_const(k, fx.value(&m, t));
                prop_assert_eq!(
                    fx.holds(&m, crate::syntax::testing::as_formula(result)),
                    fx.holds(&m_k, phi)
                );
                Ok(())
            })?;
        }

        /// Map substitution lemma, with symbols outside the map unchanged.
        #[test]
        fn substitute_map_lemma(phi in formula(), t0 in term(), t1 in term(), m in model()) {
            with_fixture(|fx| {
                let phi = fx.formula(&phi);
                let (t0, t1) = (fx.term(&t0), fx.term(&t1));
                // `k0` is Int and `k1` is Real.
                let t0 = fx.floor_if_real(t0);
                let m = fx.model(&m);
                let (Some(&k0), Some(&k1)) = (fx.ints.first(), fx.reals.last()) else {
                    return Err(TestCaseError::fail("fixture has too few symbols"));
                };
                let map = SymbolMap::from([(k0, t0.into()), (k1, t1.into())]);
                let result = substitute_map(&mut fx.ctx, &map, phi.into())?;

                let mut m_map = m.clone();
                m_map.set_const(k0, fx.value(&m, t0));
                m_map.set_const(k1, fx.value(&m, t1));
                prop_assert_eq!(
                    fx.holds(&m, crate::syntax::testing::as_formula(result)),
                    fx.holds(&m_map, phi)
                );
                Ok(())
            })?;
        }

        /// `substitute`, `substitute_const` and `substitute_map` fail exactly
        /// when some replacement that is used has a type that is not a
        /// subtype of what it replaces.
        #[test]
        fn substitution_checks_types(phi in formula(), t in term(), psi in formula()) {
            with_fixture(|fx| {
                let phi: Expr<'_> = fx.formula(&phi).into();
                let replacements: [Expr<'_>; 2] = [fx.term(&t).into(), fx.formula(&psi).into()];
                let consts: Vec<Symbol<'_>> =
                    fx.all_symbols();
                let identity: Vec<(Symbol<'_>, Expr<'_>)> =
                    consts.iter().map(|&s| (s, fx.constant(s))).collect();
                let free = fx.ctx.free_vars(phi)?;
                let occurring = fx.ctx.symbols(phi);
                for r in replacements {
                    let found = fx.ctx.expr_typ(r);
                    let ill_typed = free.values().any(|&typ| !is_subtype(found, typ));
                    let result = substitute(&mut fx.ctx, &|_, _| r, phi);
                    prop_assert_eq!(result.is_err(), ill_typed);
                    let right_kind = result.err().is_none_or(|e| matches!(e, SubstError::Var { .. }));
                    prop_assert!(right_kind);

                    for &k in &consts {
                        let k_expr = fx.constant(k);
                        let expected = fx.ctx.expr_typ(k_expr);
                        let ill_typed = occurring.contains(&k) && !is_subtype(found, expected);
                        // `k` maps to `r`; every other constant to itself.
                        let sigma = |s| {
                            if s == k {
                                return r;
                            }
                            identity.iter().find(|(c, _)| *c == s).map_or(r, |(_, e)| *e)
                        };
                        let result = substitute_const(&mut fx.ctx, &sigma, phi);
                        prop_assert_eq!(result.is_err(), ill_typed);
                        let by_map = substitute_map(&mut fx.ctx, &SymbolMap::from([(k, r)]), phi);
                        prop_assert_eq!(by_map.is_err(), ill_typed);
                        let right_kind = result.err().is_none_or(|e| matches!(e, SubstError::Const { .. }));
                        prop_assert!(right_kind);
                    }
                }
                Ok(())
            })?;
        }

        /// Substituting every variable by itself, or every constant by
        /// itself, is the identity.
        #[test]
        fn identity_substitutions(phi in formula()) {
            with_fixture(|fx| {
                let phi: Expr<'_> = fx.formula(&phi).into();
                let vars: Vec<Expr<'_>> = (0..).zip(FREE_TYPS).map(|(i, t)| fx.ctx.mk_var(i, t)).collect();
                let fallback = fx.ctx.mk_zero().into();
                let by_var = substitute(&mut fx.ctx, &|i, _| vars.get(i as usize).copied().unwrap_or(fallback), phi)?;
                prop_assert_eq!(by_var, phi);

                let syms: Vec<Symbol<'_>> = fx.all_symbols();
                let consts: Vec<(Symbol<'_>, Expr<'_>)> = syms.iter().map(|s| (*s, fx.constant(*s))).collect();
                let by_const = substitute_const(
                    &mut fx.ctx,
                    &|s| consts.iter().find(|(c, _)| *c == s).map_or(fallback, |(_, e)| *e),
                    phi,
                )?;
                prop_assert_eq!(by_const, phi);
                prop_assert_eq!(substitute_map(&mut fx.ctx, &SymbolMap::new(), phi)?, phi);
                Ok(())
            })?;
        }

        /// `rewrite` without rewriters, or with identity rewriters, is the identity.
        #[test]
        fn rewrite_identity(phi in formula()) {
            with_fixture(|fx| {
                let phi: Expr<'_> = fx.formula(&phi).into();
                prop_assert_eq!(rewrite(&mut fx.ctx, None, None, phi)?, phi);
                let id: &Rewriter<'_, '_> = &|_, e| e;
                prop_assert_eq!(rewrite(&mut fx.ctx, Some(id), Some(id), phi)?, phi);
                Ok(())
            })?;
        }

        /// A rewrite that replaces a constant fails when the constant occurs
        /// and the replacement's type is not a subtype of its type, or the
        /// replacement has free variables (which the constant lacks), whether
        /// the rewriter runs on the way down or up; on the way down, it also
        /// fails when the replacement properly contains the constant.
        #[test]
        fn rewrite_checks_types(phi in formula(), t in term(), psi in formula()) {
            with_fixture(|fx| {
                let phi: Expr<'_> = fx.formula(&phi).into();
                let replacements: [Expr<'_>; 2] = [fx.term(&t).into(), fx.formula(&psi).into()];
                let consts: Vec<Symbol<'_>> =
                    fx.all_symbols();
                let occurring = fx.ctx.symbols(phi);
                for r in replacements {
                    let found = fx.ctx.expr_typ(r);
                    for &k in &consts {
                        let k_expr = fx.constant(k);
                        let expected = fx.ctx.expr_typ(k_expr);
                        let ill_typed = occurring.contains(&k) && !is_subtype(found, expected);
                        // A constant has no free variables, so replacing it
                        // with an open expression introduces some.
                        let opens = occurring.contains(&k) && !fx.ctx.is_closed(r);
                        let replace: &Rewriter<'_, '_> = &|_, e| if e == k_expr { r } else { e };
                        // On the way down, `r` is itself rewritten: if it
                        // properly contains `k`, rewriting `k` reaches `k`.
                        let cycle = occurring.contains(&k)
                            && r != k_expr
                            && fx.ctx.symbols(r).contains(&k);
                        let down = rewrite(&mut fx.ctx, Some(replace), None, phi);
                        prop_assert_eq!(down.is_err(), ill_typed || opens || cycle);
                        if cycle && !ill_typed && !opens {
                            prop_assert_eq!(down, Err(RewriteError::Cycle));
                        }
                        let up = rewrite(&mut fx.ctx, None, Some(replace), phi);
                        prop_assert_eq!(up.is_err(), ill_typed || opens);
                        if opens && !ill_typed {
                            let new_var = matches!(up, Err(RewriteError::NewFreeVar { .. }));
                            prop_assert!(new_var);
                        }
                    }
                }
                Ok(())
            })?;
        }

        /// Substitution fails when its result uses a free variable at two
        /// types: generated formulas use their variables at type `Int`, so
        /// replacing a real constant with variable 0 at type `Real` fails
        /// exactly when the constant occurs and variable 0 is free.
        #[test]
        fn substitution_rejects_variable_conflicts(phi in formula()) {
            with_fixture(|fx| {
                let phi: Expr<'_> = fx.formula(&phi).into();
                let Some(&r) = fx.reals.first() else {
                    return Err(TestCaseError::fail("fixture has no real symbols"));
                };
                let v0 = fx.ctx.mk_var(0, TypFo::Real);
                let conflict = fx.ctx.symbols(phi).contains(&r)
                    && fx.ctx.free_vars(phi)?.contains_key(&0);
                let result = substitute_map(&mut fx.ctx, &SymbolMap::from([(r, v0)]), phi);
                prop_assert_eq!(result.is_err(), conflict);
                let right_kind = result.err().is_none_or(|e| matches!(e, SubstError::Vars(_)));
                prop_assert!(right_kind);
                Ok(())
            })?;
        }

        /// Rewriting stops at the first error: once a rewriter has returned
        /// an ill-typed result, no rewriter is called again, and no
        /// ill-sorted node is left in the context.
        #[test]
        fn rewrite_stops_at_first_error(phi in formula(), psi in formula()) {
            with_fixture(|fx| {
                let phi: Expr<'_> = fx.formula(&phi).into();
                let bad: Expr<'_> = fx.formula(&psi).into();
                for &k in fx.ints.clone().iter() {
                    let k_expr = fx.constant(k);
                    let failed = std::cell::Cell::new(false);
                    let called_after = std::cell::Cell::new(false);
                    let replace: &Rewriter<'_, '_> = &|_, e| {
                        if failed.get() {
                            called_after.set(true);
                        }
                        if e == k_expr {
                            failed.set(true);
                            bad
                        } else {
                            e
                        }
                    };
                    for (down, up) in [(Some(replace), None), (None, Some(replace))] {
                        failed.set(false);
                        let result = rewrite(&mut fx.ctx, down, up, phi);
                        prop_assert_eq!(result.is_err(), failed.get());
                        prop_assert!(!called_after.get());
                        all_nodes_printable(&fx.ctx);
                    }
                }
                Ok(())
            })?;
        }

        /// Substitution stops at the first ill-typed replacement: `subst` is
        /// not called again, and no ill-sorted node is left in the context.
        #[test]
        fn substitution_stops_at_first_error(phi in formula(), psi in formula()) {
            with_fixture(|fx| {
                let phi: Expr<'_> = fx.formula(&phi).into();
                let bad: Expr<'_> = fx.formula(&psi).into();
                // Ill-typed for every variable: a number for a Bool
                // variable, a formula otherwise.
                let bad_num: Expr<'_> = fx.ctx.mk_zero().into();
                let failed = std::cell::Cell::new(false);
                let called_after = std::cell::Cell::new(false);
                let result = substitute(&mut fx.ctx, &|_, typ| {
                    called_after.set(called_after.get() || failed.get());
                    failed.set(true);
                    if typ == TypFo::Bool { bad_num } else { bad }
                }, phi);
                prop_assert_eq!(result.is_err(), failed.get());
                prop_assert!(!called_after.get());
                failed.set(false);
                let ints = fx.ints.clone();
                let consts: Vec<(Symbol<'_>, Expr<'_>)> = fx
                    .reals
                    .clone()
                    .into_iter()
                    .chain(fx.props.clone())
                    .chain(fx.arrays.clone())
                    .map(|s| (s, fx.constant(s)))
                    .collect();
                let result = substitute_const(&mut fx.ctx, &|s| {
                    called_after.set(called_after.get() || failed.get());
                    if ints.contains(&s) {
                        failed.set(true);
                        return bad;
                    }
                    consts.iter().find(|(c, _)| *c == s).map_or(bad, |(_, e)| *e)
                }, phi);
                prop_assert_eq!(result.is_err(), failed.get());
                prop_assert!(!called_after.get());
                all_nodes_printable(&fx.ctx);
                Ok(())
            })?;
        }

        /// A bottom-up rewrite that replaces a constant by a closed term has
        /// the same meaning as substituting that term for the constant.
        #[test]
        fn rewrite_up_reaches_every_node(phi in formula(), n in -3_i64..=3, m in model()) {
            with_fixture(|fx| {
                let phi = fx.formula(&phi);
                let m = fx.model(&m);
                let Some(&k) = fx.ints.first() else {
                    return Err(TestCaseError::fail("fixture has no integer symbols"));
                };
                let k_expr = fx.constant(k);
                let lit: Expr<'_> = fx.ctx.mk_int(n).into();
                let up: &Rewriter<'_, '_> = &|_, e| if e == k_expr { lit } else { e };
                let result = rewrite(&mut fx.ctx, None, Some(up), phi.into())?;

                let mut m_k = m.clone();
                m_k.set_const(k, crate::num::QQ::of_i64(n));
                prop_assert_eq!(
                    fx.holds(&m, crate::syntax::testing::as_formula(result)),
                    fx.holds(&m_k, phi)
                );
                Ok(())
            })?;
        }
    }

    /// Traversals are linear in the size of the expression DAG (module
    /// documentation). `doubling(x, n)` has `n + 1` nodes but `2^n` leaves
    /// as a tree; with n = 64 any traversal that is not memoised would not
    /// terminate.
    #[test]
    fn traversals_are_linear_in_dag_size() -> Result<(), TestCaseError> {
        fn doubling<'id>(fx: &mut Fixture<'id>, base: ArithTerm<'id>, n: usize) -> ArithTerm<'id> {
            (0..n).fold(base, |t, _| fx.ctx.mk_add(&[t, t]))
        }
        with_fixture(|fx| {
            let x = fx.ctx.mk_symbol("x", Typ::Int);
            let y = fx.ctx.mk_symbol("y", Typ::Int);
            let (x_term, y_term) = (fx.arith_const(x), fx.arith_const(y));
            let big = doubling(fx, x_term, 64);
            let v1 = arith(fx.ctx.mk_var(1, TypFo::Int));
            let body = fx.ctx.mk_leq(big, v1);
            let phi: Expr<'_> = fx.ctx.mk_exists("z", TypFo::Int, body)?.into();

            let renamed = substitute_const(&mut fx.ctx, &|_| y_term.into(), phi)?;
            assert_eq!(fx.ctx.symbols(renamed), SymbolSet::from([y]));

            let v3 = fx.ctx.mk_var(3, TypFo::Int);
            let shifted = substitute(&mut fx.ctx, &|_, _| v3, phi)?;
            assert_eq!(
                fx.ctx.free_vars(shifted)?.into_keys().collect::<Vec<_>>(),
                vec![3]
            );

            assert_eq!(rewrite(&mut fx.ctx, None, None, phi)?, phi);
            Ok(())
        })
    }

    /// A rewriter that narrows a bound variable's type (`#0 : Real` to
    /// `#0 : Int` under `exists x : Real`) is rejected, not rebuilt into an
    /// ill-typed quantifier.
    #[test]
    fn rewrite_rejects_narrowing_a_bound_variable() -> Result<(), TestCaseError> {
        with_fixture(|fx| {
            let x_real = fx.ctx.mk_var(0, TypFo::Real);
            let x_int = fx.ctx.mk_var(0, TypFo::Int);
            let zero = fx.ctx.mk_zero();
            let body = fx.ctx.mk_leq(arith(x_real), zero);
            let phi: Expr<'_> = fx.ctx.mk_exists("x", TypFo::Real, body)?.into();
            let narrow: &Rewriter<'_, '_> = &|_, e| if e == x_real { x_int } else { e };
            assert_eq!(
                rewrite(&mut fx.ctx, None, Some(narrow), phi),
                Err(RewriteError::NewFreeVar { index: 0 })
            );
            all_nodes_printable(&fx.ctx);
            Ok(())
        })
    }
}
