//! Negation normal form.

use crate::syntax::context::Context;
use crate::syntax::expr::{ExprId, Formula, SExprNode};
use crate::syntax::traverse::{memo_dfs, rebuild, Step};

/// Convert a formula to negation normal form.
///
/// Negations are pushed inward through `&&`, `||`, quantifiers and the
/// branches of `ite`, and are eliminated on arithmetic atoms:
/// `!(a <= b)` becomes `b < a`, `!(a < b)` becomes `b <= a`, and
/// `!(a = b)` becomes `a < b || b < a`. Afterwards, at the Boolean level
/// (including `ite` conditions, but not inside arithmetic terms or the
/// arguments of function applications), `!` only appears directly above
/// array equalities and propositions.
pub fn nnf<'id>(ctx: &mut Context<'id>, formula: Formula<'id>) -> Formula<'id> {
    // Keys are `(id, negate)`: the NNF of `id`, or of `!id` if `negate`.
    // A `None` plan passes the single child's result through.
    let id = memo_dfs(
        ctx,
        (formula.id, false),
        |ctx, &(id, negate)| nnf_step(ctx, id, negate),
        |ctx, plan, values| match plan {
            Some(template) => rebuild(ctx, template, values),
            None => values.first().copied().unwrap_or(formula.id),
        },
    );
    Formula {
        id,
        _phantom: std::marker::PhantomData,
    }
}

type NnfStep<'id> = Step<(ExprId, bool), ExprId, Option<SExprNode<'id>>>;

/// One step of the NNF of `id` (or of `!id` if `negate`): either the result,
/// or the subproblems and the node to rebuild from their results.
///
/// `id` must be a formula: arithmetic subterms are never visited.
fn nnf_step<'id>(ctx: &mut Context<'id>, id: ExprId, negate: bool) -> NnfStep<'id> {
    let rebuild_from = |template: SExprNode<'id>, polarities: &[bool]| {
        let mut children = Vec::new();
        let mut i = 0;
        template.for_each_child(|c| {
            children.push((c, polarities.get(i).copied().unwrap_or(negate)));
            i += 1;
        });
        Step::Children(children, Some(template))
    };
    let intern = |ctx: &mut Context<'id>, node| Step::Done(ctx.intern_node(node));
    match ctx.node(id).clone() {
        SExprNode::Not(inner) => Step::Children(vec![(inner, !negate)], None),
        SExprNode::True if negate => intern(ctx, SExprNode::False),
        SExprNode::False if negate => intern(ctx, SExprNode::True),
        SExprNode::And(cs) if negate => rebuild_from(SExprNode::Or(cs), &[]),
        SExprNode::Or(cs) if negate => rebuild_from(SExprNode::And(cs), &[]),
        SExprNode::Exists(name, typ, body) if negate => {
            rebuild_from(SExprNode::Forall(name, typ, body), &[])
        }
        SExprNode::Forall(name, typ, body) if negate => {
            rebuild_from(SExprNode::Exists(name, typ, body), &[])
        }
        node @ (SExprNode::And(_)
        | SExprNode::Or(_)
        | SExprNode::Exists(..)
        | SExprNode::Forall(..)) => rebuild_from(node, &[]),
        // !(ite c t e) = ite c !t !e; the condition keeps its polarity.
        node @ SExprNode::Ite(..) => rebuild_from(node, &[false, negate, negate]),
        SExprNode::Leq(a, b) if negate => intern(ctx, SExprNode::Lt(b, a)),
        SExprNode::Lt(a, b) if negate => intern(ctx, SExprNode::Leq(b, a)),
        SExprNode::Eq(a, b) if negate => {
            let lt = ctx.intern_node(SExprNode::Lt(a, b));
            let gt = ctx.intern_node(SExprNode::Lt(b, a));
            intern(ctx, SExprNode::Or(vec![lt, gt]))
        }
        // Remaining atoms and propositions.
        _ if negate => intern(ctx, SExprNode::Not(id)),
        _ => Step::Done(id),
    }
}

#[cfg(test)]
mod tests {
    use hashbrown::HashMap;
    use proptest::prelude::*;

    use super::*;
    use crate::syntax::testing::{formula, model, with_fixture};
    use crate::syntax::{Atom, FormulaView};

    /// Is `f` in negation normal form at the Boolean level: is every `!`
    /// applied directly to an array equality or a proposition? Atoms are not
    /// inspected internally (terms may contain arbitrary `ite` conditions).
    /// Visits each DAG node once.
    fn is_nnf<'id>(ctx: &Context<'id>, f: Formula<'id>) -> bool {
        let mut seen = HashMap::new();
        let mut stack = vec![f];
        while let Some(f) = stack.pop() {
            if seen.insert(f.id, ()).is_some() {
                continue;
            }
            match ctx.view_formula(f) {
                FormulaView::Not(g) => {
                    if !matches!(
                        ctx.view_formula(g),
                        FormulaView::Atom(Atom::ArrEq(..)) | FormulaView::Proposition(_)
                    ) {
                        return false;
                    }
                }
                FormulaView::And(gs) | FormulaView::Or(gs) => stack.extend(gs),
                FormulaView::Quantify(_, _, _, g) => stack.push(g),
                FormulaView::Ite(c, t, e) => stack.extend([c, t, e]),
                FormulaView::True
                | FormulaView::False
                | FormulaView::Atom(_)
                | FormulaView::Proposition(_) => {}
            }
        }
        true
    }

    proptest! {
        /// `nnf` preserves meaning.
        #[test]
        fn nnf_is_equivalent(phi in formula(), m in model()) {
            with_fixture(|fx| {
                let phi = fx.formula(&phi);
                let m = fx.model(&m);
                let result = nnf(&mut fx.ctx, phi);
                prop_assert_eq!(fx.holds(&m, result), fx.holds(&m, phi));
                Ok(())
            })?;
        }

        /// The output of `nnf` is in negation normal form.
        #[test]
        fn nnf_output_is_nnf(phi in formula()) {
            with_fixture(|fx| {
                let phi = fx.formula(&phi);
                let result = nnf(&mut fx.ctx, phi);
                prop_assert!(is_nnf(&fx.ctx, result));
                Ok(())
            })?;
        }
    }

    /// `nnf` is linear in the size of the formula DAG: `phi_{i+1} =
    /// !(phi_i && phi_i)` has 2^64 leaves as a tree but 129 DAG nodes.
    #[test]
    fn nnf_is_linear_in_dag_size() -> Result<(), TestCaseError> {
        with_fixture(|fx| {
            let base = fx.ctx.mk_true();
            let phi = (0..64).fold(base, |phi, _| {
                let conj = fx.ctx.mk_and(&[phi, phi]);
                fx.ctx.mk_not(conj)
            });
            let result = nnf(&mut fx.ctx, phi);
            assert!(is_nnf(&fx.ctx, result));
            Ok(())
        })
    }
}
