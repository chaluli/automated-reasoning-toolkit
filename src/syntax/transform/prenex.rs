//! Prenex normal form.

use crate::syntax::context::Context;
use crate::syntax::expr::{Expr, ExprId, Formula, Quantifier, SExprNode};
use crate::syntax::substitution::{shift_vars, IndexOverflow};
use crate::syntax::traverse::{map_with_depth, memo_dfs, rebuild, try_memo_dfs, Quantified, Step};
use crate::syntax::types::TypFo;

/// Convert a formula to prenex normal form: a block of quantifiers over a
/// quantifier-free matrix.
///
/// The result is equivalent to `formula` (assuming, as usual, that every
/// type has at least one value). Its matrix contains no quantifiers at all,
/// including inside arithmetic terms (in `ite` conditions) and in the
/// arguments of function applications. A formula that is already in prenex
/// normal form is returned unchanged.
///
/// Quantifiers are pulled out of `&&`, `||`, `!` (dualised) and the branches
/// of `ite`. Where a quantified formula cannot be pulled out directly it is
/// first expanded by cases:
/// - a formula `ite(c, t, e)` whose condition `c` contains a quantifier
///   becomes `(c && t) || (!c && e)`, since `c` occurs both positively and
///   negatively;
/// - an atom `A` with a quantified formula `p` inside one of its terms
///   becomes `(p && A[p := true]) || (!p && A[p := false])`.
///
/// When several subformulas each contribute quantifiers, those of earlier
/// subformulas end up outermost.
///
/// Expansion by cases copies the quantified formula, once negated, so each
/// copy contributes its own quantifiers to the prefix. With quantified
/// formulas nested in conditions, the result can be exponentially larger
/// than `formula`.
///
/// # Errors
///
/// Returns [`IndexOverflow`] if pulling quantifiers out over a free
/// variable would take its de Bruijn index past `u32::MAX` (only possible
/// for a free variable within that many of `u32::MAX`, or a prefix of more
/// than `u32::MAX` quantifiers).
pub fn prenex<'id>(
    ctx: &mut Context<'id>,
    formula: Formula<'id>,
) -> Result<Formula<'id>, IndexOverflow> {
    let mut state = State {
        ctx,
        quantified: Quantified::default(),
    };
    let lifted = lift(&mut state, formula.id);
    let (prefix, matrix) = pull(&mut state, lifted)?;
    let id = prefix
        .into_iter()
        .rev()
        .fold(matrix, |body, (q, name, typ)| {
            state.ctx.intern_node(match q {
                Quantifier::Exists => SExprNode::Exists(name, typ, body),
                Quantifier::Forall => SExprNode::Forall(name, typ, body),
            })
        });
    Ok(Formula {
        id,
        _phantom: std::marker::PhantomData,
    })
}

/// `formula` with quantifiers only under `&&`, `||`, `!`, quantifiers and
/// the branches of formula `ite`s: [`prenex`]'s first stage. A formula
/// `ite` with a quantified condition, or an atom with a quantified formula
/// inside a term, is expanded by cases as [`prenex`] describes. The result
/// is equivalent to `formula`.
pub(crate) fn lift_quantifiers<'id>(ctx: &mut Context<'id>, formula: Formula<'id>) -> Formula<'id> {
    let mut state = State {
        ctx,
        quantified: Quantified::default(),
    };
    let id = lift(&mut state, formula.id);
    Formula {
        id,
        _phantom: std::marker::PhantomData,
    }
}

/// A quantifier prefix, outermost first.
type Prefix = Vec<(Quantifier, String, TypFo)>;

struct State<'a, 'id> {
    ctx: &'a mut Context<'id>,
    quantified: Quantified,
}

impl State<'_, '_> {
    /// Whether `root` contains a quantifier anywhere, including inside terms.
    fn has_quantifier(&mut self, root: ExprId) -> bool {
        self.quantified.contains(self.ctx, root)
    }

    fn is_formula(&self, id: ExprId) -> bool {
        matches!(self.ctx.id_to_expr_pub(id), Expr::Formula(_))
    }

    /// A formula with a quantifier that occurs inside a term of the atom
    /// `atom` (an `ite` condition or a function argument), not under any
    /// other formula of those terms.
    fn quantified_formula_in_terms(&mut self, atom: ExprId) -> Option<ExprId> {
        let mut stack = Vec::new();
        self.ctx.node(atom).for_each_child(|c| stack.push(c));
        while let Some(id) = stack.pop() {
            if !self.has_quantifier(id) {
                continue;
            }
            if self.is_formula(id) {
                return Some(id);
            }
            self.ctx.node(id).for_each_child(|c| stack.push(c));
        }
        None
    }

    /// `atom` with every occurrence of the formula `p` outside binders
    /// replaced by `value`. (Under a binder `p`'s variables mean something
    /// else, so those occurrences are not `p`.)
    fn replace_formula(&mut self, atom: ExprId, p: ExprId, value: bool) -> ExprId {
        let value = self.ctx.intern_node(if value {
            SExprNode::True
        } else {
            SExprNode::False
        });
        let replaced = map_with_depth(
            self.ctx,
            atom,
            &mut |_, depth, id| {
                Ok::<_, std::convert::Infallible>((depth == 0 && id == p).then_some(value))
            },
            &mut |_, _| Ok(()),
        );
        let Ok(replaced) = replaced;
        replaced
    }
}

/// How [`lift`] rebuilds a node from its children's results.
enum LiftPlan<'id> {
    /// Re-intern the node with the new children.
    Rebuild(SExprNode<'id>),
    /// Children `[c, t, e]`: build `(c && t) || (!c && e)`.
    Cases,
}

/// Remove quantifiers from places [`pull`] cannot move them out of: `ite`
/// conditions and terms. Formula `ite`s with a quantified condition, and
/// atoms with a quantified formula inside a term, are expanded by cases.
fn lift(state: &mut State<'_, '_>, root: ExprId) -> ExprId {
    memo_dfs(
        state,
        root,
        |state, &id| {
            if !state.has_quantifier(id) {
                return Step::Done(id);
            }
            let node = state.ctx.node(id).clone();
            match node {
                SExprNode::And(_)
                | SExprNode::Or(_)
                | SExprNode::Not(_)
                | SExprNode::Exists(..)
                | SExprNode::Forall(..) => children_of(node),
                SExprNode::Ite(c, t, e) if state.has_quantifier(c) => {
                    Step::Children(vec![c, t, e], LiftPlan::Cases)
                }
                SExprNode::Ite(..) => children_of(node),
                // An atom or proposition with a quantifier inside its terms.
                _ => match state.quantified_formula_in_terms(id) {
                    Some(p) => {
                        let if_true = state.replace_formula(id, p, true);
                        let if_false = state.replace_formula(id, p, false);
                        Step::Children(vec![p, if_true, if_false], LiftPlan::Cases)
                    }
                    // Unreachable: a quantifier in an atom is inside a
                    // formula, and the formulas in an atom are in its terms.
                    None => Step::Done(id),
                },
            }
        },
        |state, plan, values| match (plan, values.as_slice()) {
            (LiftPlan::Rebuild(node), _) => rebuild(state.ctx, node, values),
            (LiftPlan::Cases, &[c, t, e]) => {
                let not_c = state.ctx.intern_node(SExprNode::Not(c));
                let then_case = state.ctx.intern_node(SExprNode::And(vec![c, t]));
                let else_case = state.ctx.intern_node(SExprNode::And(vec![not_c, e]));
                state
                    .ctx
                    .intern_node(SExprNode::Or(vec![then_case, else_case]))
            }
            // Unreachable: `Cases` always has three children.
            (LiftPlan::Cases, _) => values.first().copied().unwrap_or(root),
        },
    )
}

fn children_of<'id>(node: SExprNode<'id>) -> Step<ExprId, ExprId, LiftPlan<'id>> {
    let mut children = Vec::new();
    node.for_each_child(|c| children.push(c));
    Step::Children(children, LiftPlan::Rebuild(node))
}

/// How [`pull`] combines a node's children's prefixes and matrices.
enum PullPlan {
    Quantify(Quantifier, String, TypFo),
    Not,
    And,
    Or,
    /// Children `[t, e]`, under the quantifier-free condition.
    Ite(ExprId),
    /// Unreachable after [`lift`]; keeps the node as it is.
    Keep(ExprId),
}

/// Split a formula in which quantifiers only occur under `&&`, `||`, `!`,
/// quantifiers and `ite` branches into a prefix and a quantifier-free
/// matrix.
///
/// # Errors
///
/// Returns [`IndexOverflow`] as [`prenex`] does.
fn pull(state: &mut State<'_, '_>, root: ExprId) -> Result<(Prefix, ExprId), IndexOverflow> {
    try_memo_dfs(
        state,
        root,
        |state, &id| {
            if !state.has_quantifier(id) {
                return Ok(Step::Done((Vec::new(), id)));
            }
            Ok(match state.ctx.node(id).clone() {
                SExprNode::Exists(name, typ, body) => Step::Children(
                    vec![body],
                    PullPlan::Quantify(Quantifier::Exists, name, typ),
                ),
                SExprNode::Forall(name, typ, body) => Step::Children(
                    vec![body],
                    PullPlan::Quantify(Quantifier::Forall, name, typ),
                ),
                SExprNode::Not(f) => Step::Children(vec![f], PullPlan::Not),
                SExprNode::And(fs) => Step::Children(fs, PullPlan::And),
                SExprNode::Or(fs) => Step::Children(fs, PullPlan::Or),
                SExprNode::Ite(c, t, e) => Step::Children(vec![t, e], PullPlan::Ite(c)),
                _ => Step::Children(Vec::new(), PullPlan::Keep(id)),
            })
        },
        |state, plan, values| {
            Ok(match plan {
                PullPlan::Quantify(q, name, typ) => {
                    let (mut prefix, matrix) = values
                        .into_iter()
                        .next()
                        .unwrap_or_else(|| (Vec::new(), root));
                    prefix.insert(0, (q, name, typ));
                    (prefix, matrix)
                }
                PullPlan::Not => {
                    let (prefix, matrix) = values
                        .into_iter()
                        .next()
                        .unwrap_or_else(|| (Vec::new(), root));
                    let prefix = prefix
                        .into_iter()
                        .map(|(q, name, typ)| (q.dual(), name, typ))
                        .collect();
                    (prefix, state.ctx.intern_node(SExprNode::Not(matrix)))
                }
                PullPlan::And => {
                    let (prefix, matrices) = combine(state.ctx, values)?;
                    (prefix, state.ctx.intern_node(SExprNode::And(matrices)))
                }
                PullPlan::Or => {
                    let (prefix, matrices) = combine(state.ctx, values)?;
                    (prefix, state.ctx.intern_node(SExprNode::Or(matrices)))
                }
                PullPlan::Ite(c) => {
                    let (prefix, matrices) = combine(state.ctx, values)?;
                    let c = shift_vars(state.ctx, 0, prefix_len(&prefix)?, c)?;
                    let node = match matrices.as_slice() {
                        &[t, e] => SExprNode::Ite(c, t, e),
                        // Unreachable: an `ite` has two branches.
                        _ => SExprNode::False,
                    };
                    (prefix, state.ctx.intern_node(node))
                }
                PullPlan::Keep(id) => (Vec::new(), id),
            })
        },
    )
}

/// The number of quantifiers in `prefix`.
///
/// # Errors
///
/// Returns [`IndexOverflow`] if there are more than `u32::MAX`, more
/// variables than de Bruijn indices can number.
fn prefix_len(prefix: &Prefix) -> Result<u32, IndexOverflow> {
    u32::try_from(prefix.len()).map_err(|_| IndexOverflow)
}

/// Concatenate the prefixes of formulas that are about to be joined by a
/// connective, the first outermost, and shift each matrix so that it refers
/// to its own quantifiers in the combined prefix: a matrix's own variables
/// are moved past the quantifiers that now come after its own, and its free
/// variables past all the others.
///
/// # Errors
///
/// Returns [`IndexOverflow`] as [`prenex`] does.
fn combine(
    ctx: &mut Context<'_>,
    parts: Vec<(Prefix, ExprId)>,
) -> Result<(Prefix, Vec<ExprId>), IndexOverflow> {
    let mut lens = Vec::with_capacity(parts.len());
    let mut total: u32 = 0;
    for (own, _) in &parts {
        let n = prefix_len(own)?;
        total = total.checked_add(n).ok_or(IndexOverflow)?;
        lens.push(n);
    }
    let mut before = 0;
    let mut prefix = Vec::new();
    let mut matrices = Vec::new();
    for ((own, matrix), n) in parts.into_iter().zip(lens) {
        // `before + n <= total`, so neither operation can overflow.
        let after = total - before - n;
        let matrix = shift_vars(ctx, n, before, matrix)?;
        matrices.push(shift_vars(ctx, 0, after, matrix)?);
        before += n;
        prefix.extend(own);
    }
    Ok((prefix, matrices))
}

#[cfg(test)]
mod tests {
    use proptest::prelude::*;

    use super::*;
    use std::collections::BTreeMap;

    use crate::syntax::testing::{
        as_formula, formula, model, with_fixture, Domains, Fixture, FormulaR, ModelR, Val,
    };
    use crate::syntax::traverse::visit;
    use crate::syntax::FormulaView;

    /// Split `f` into its leading quantifiers (outermost first) and the
    /// formula under them.
    fn split_prefix<'id>(
        ctx: &Context<'id>,
        mut f: Formula<'id>,
    ) -> (Vec<(Quantifier, TypFo)>, Formula<'id>) {
        let mut prefix = Vec::new();
        while let FormulaView::Quantify(q, _, typ, body) = ctx.view_formula(f) {
            prefix.push((q, typ));
            f = body;
        }
        (prefix, f)
    }

    /// Is `f` a block of quantifiers over a matrix with no quantifier
    /// anywhere, including inside terms?
    fn is_prenex<'id>(ctx: &Context<'id>, f: Formula<'id>) -> bool {
        let (_, matrix) = split_prefix(ctx, f);
        let mut quantifier_free = true;
        visit(ctx, matrix.id, |id| {
            quantifier_free &= !ctx.node(id).is_binder()
        });
        quantifier_free
    }

    /// The number of assignments the evaluator may try for `f`'s leading
    /// quantifiers: the product of their domains' sizes.
    fn prefix_assignments<'id>(fx: &Fixture<'id>, f: Formula<'id>) -> usize {
        split_prefix(&fx.ctx, f)
            .0
            .into_iter()
            .fold(1, |n: usize, (_, typ)| {
                n.saturating_mul(fx.domains.values(typ).len())
            })
    }

    /// Check that `prenex` preserves the meaning of `phi` at `m`, with
    /// quantifiers ranging over `domains`. Expansion by cases can make the
    /// prefix too long to evaluate by enumeration; those cases are skipped.
    fn check_equivalent(phi: &FormulaR, m: &ModelR, domains: Domains) -> Result<(), TestCaseError> {
        with_fixture(|fx| {
            fx.domains = domains;
            let phi = fx.formula(phi);
            let m = fx.model(m);
            let result = prenex(&mut fx.ctx, phi).map_err(fail)?;
            let feasible = prefix_assignments(fx, result) <= 50_000;
            prop_assume!(feasible);
            prop_assert_eq!(fx.holds(&m, result), fx.holds(&m, phi));
            Ok(())
        })
    }

    /// Lift an error into a test failure.
    fn fail(e: impl std::fmt::Display) -> TestCaseError {
        TestCaseError::fail(e.to_string())
    }

    /// Lift a free-variable error into a test failure.
    fn free_vars<'id>(
        ctx: &Context<'id>,
        f: Formula<'id>,
    ) -> Result<BTreeMap<u32, TypFo>, TestCaseError> {
        ctx.free_vars(f)
            .map_err(|e| TestCaseError::fail(format!("ill-typed variables: {e:?}")))
    }

    proptest! {
        /// Pulling `d` quantifiers out over free variable `index` fails
        /// exactly when the shifted index would not fit in a `u32`.
        #[test]
        fn prenex_overflows_exactly_past_u32_max(
            d in 1..4_u32,
            index in (u32::MAX - 5)..=u32::MAX,
        ) {
            Context::scope(|mut ctx| {
                // `v_index && exists^d. x`
                let v = as_formula(ctx.mk_var(index, TypFo::Bool));
                let mut q = as_formula(ctx.mk_var(0, TypFo::Bool));
                for _ in 0..d {
                    q = ctx.mk_exists("x", TypFo::Bool, q).map_err(fail)?;
                }
                let phi = ctx.mk_and(&[v, q]);
                match prenex(&mut ctx, phi) {
                    Ok(result) => {
                        prop_assert!(index.checked_add(d).is_some());
                        let free = ctx.free_vars(result).map_err(fail)?;
                        prop_assert_eq!(free.into_iter().collect::<Vec<_>>(), vec![(index, TypFo::Bool)]);
                    }
                    Err(e) => {
                        prop_assert!(index.checked_add(d).is_none());
                        prop_assert_eq!(e, IndexOverflow);
                    }
                }
                Ok(())
            })?;
        }

        /// `prenex` preserves meaning.
        #[test]
        fn prenex_is_equivalent(phi in formula(), m in model()) {
            check_equivalent(&phi, &m, Domains::Full)?;
        }

        /// `prenex` preserves meaning when quantifiers range over small
        /// domains, where long prefixes can still be evaluated (so fewer
        /// cases are skipped).
        #[test]
        fn prenex_is_equivalent_on_small_domains(phi in formula(), m in model()) {
            check_equivalent(&phi, &m, Domains::Small)?;
        }

        /// `prenex` introduces no free variable or symbol: it may drop
        /// some (for example, by dropping a vacuous quantifier), but every
        /// one it keeps has its original type.
        #[test]
        fn prenex_preserves_free_vars_and_symbols(phi in formula()) {
            with_fixture(|fx| {
                let phi = fx.formula(&phi);
                let result = prenex(&mut fx.ctx, phi).map_err(fail)?;
                let before = free_vars(&fx.ctx, phi)?;
                let after = free_vars(&fx.ctx, result)?;
                for (i, typ) in after {
                    prop_assert_eq!(before.get(&i), Some(&typ), "variable {}", i);
                }
                let symbols_kept = fx.ctx.symbols(result).is_subset(&fx.ctx.symbols(phi));
                prop_assert!(symbols_kept);
                Ok(())
            })?;
        }

        /// Converting `!phi` gives the dual prefix of converting `phi`:
        /// the same variable types, with every quantifier flipped.
        #[test]
        fn prenex_of_negation_dualises_prefix(phi in formula()) {
            with_fixture(|fx| {
                let phi = fx.formula(&phi);
                let not_phi = fx.ctx.mk_not(phi);
                let positive = prenex(&mut fx.ctx, phi).map_err(fail)?;
                let negative = prenex(&mut fx.ctx, not_phi).map_err(fail)?;
                let dual: Vec<_> = split_prefix(&fx.ctx, positive)
                    .0
                    .into_iter()
                    .map(|(q, typ)| (q.dual(), typ))
                    .collect();
                prop_assert_eq!(split_prefix(&fx.ctx, negative).0, dual);
                Ok(())
            })?;
        }

        /// The output of `prenex` is in prenex normal form.
        #[test]
        fn prenex_output_is_prenex(phi in formula()) {
            with_fixture(|fx| {
                let phi = fx.formula(&phi);
                let result = prenex(&mut fx.ctx, phi).map_err(fail)?;
                prop_assert!(is_prenex(&fx.ctx, result));
                Ok(())
            })?;
        }

        /// A formula already in prenex normal form is returned unchanged.
        #[test]
        fn prenex_fixes_prenex_formulas(phi in formula()) {
            with_fixture(|fx| {
                let phi = fx.formula(&phi);
                let once = prenex(&mut fx.ctx, phi).map_err(fail)?;
                prop_assert_eq!(prenex(&mut fx.ctx, once).map_err(fail)?, once);
                if is_prenex(&fx.ctx, phi) {
                    prop_assert_eq!(once, phi);
                }
                Ok(())
            })?;
        }
    }

    /// A quantified formula `p` is expanded by cases only where it occurs
    /// outside every binder in its atom: under a binder, the same expression
    /// refers to other variables. Here `p = exists y. y && x` (`x` the free
    /// Boolean variable 0, so `p` means `x`), and the atom also contains
    /// `chi = forall z. ite(p, 1, 0) <= 0`, in which `p` means `z` (so `chi`
    /// is false). Both orders of the two summands are checked, for both
    /// values of `x`. Variables are Boolean to keep evaluation cheap.
    #[test]
    fn prenex_respects_binders_in_atoms() -> Result<(), TestCaseError> {
        with_fixture(|fx| {
            let ctx = &mut fx.ctx;
            let (zero, one) = (ctx.mk_zero(), ctx.mk_one());
            let y = as_formula(ctx.mk_var(0, TypFo::Bool));
            let x = as_formula(ctx.mk_var(1, TypFo::Bool));
            let y_and_x = ctx.mk_and(&[y, x]);
            let p = ctx.mk_exists("y", TypFo::Bool, y_and_x)?;
            let p_value = ctx.mk_arith_ite(p, one, zero);
            let le_zero = ctx.mk_leq(p_value, zero);
            let chi = ctx.mk_forall("z", TypFo::Bool, le_zero)?;
            let chi_value = ctx.mk_arith_ite(chi, one, zero);
            for summands in [[p_value, chi_value], [chi_value, p_value]] {
                let sum = fx.ctx.mk_add(&summands);
                let atom = fx.ctx.mk_leq(sum, zero);
                let result = prenex(&mut fx.ctx, atom).map_err(fail)?;
                for x in [false, true] {
                    let m = fx.model(&ModelR {
                        ints: Vec::new(),
                        reals: Vec::new(),
                        props: Vec::new(),
                        arrays: Vec::new(),
                        free: vec![Val::Bool(x)],
                    });
                    // `atom` is `ite(x, 1, 0) + 0 <= 0`, that is, `!x`.
                    prop_assert_eq!(fx.holds(&m, atom), !x);
                    prop_assert_eq!(fx.holds(&m, result), !x);
                }
            }
            Ok(())
        })
    }
}
