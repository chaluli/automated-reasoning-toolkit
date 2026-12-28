//! Miniscoping: pushing quantifiers inward as far as they go.

use crate::syntax::context::Context;
use crate::syntax::expr::{Expr, ExprId, Formula, Quantifier, SExprNode};
use crate::syntax::substitution::{rename_vars, rewrite_formula, swap_innermost_vars};
use crate::syntax::traverse::{memo_dfs, Step};
use crate::syntax::types::TypFo;

/// Push every quantifier of `formula` as far inward as it goes: the
/// opposite of [`prenex`](super::prenex), as in SRK's `miniscope`.
///
/// The result is equivalent to `formula`. Working from the innermost
/// quantifiers out, a quantifier `Q x` is moved:
/// - past `!`, becoming its dual;
/// - into the conjuncts or disjuncts that mention `x`, the others moving out
///   of its scope. It distributes over `||` if it is `exists`, and over `&&`
///   if it is `forall`. Otherwise it stays over the junction of the
///   conjuncts (or disjuncts) that mention `x`, unless there is only one;
/// - into both branches of an `ite` whose condition does not mention `x`;
/// - past a quantifier of the same kind (`exists x. exists y. p` is
///   `exists y. exists x. p`), if it can then move further in.
///
/// A quantifier whose variable does not occur (a vacuous quantifier,
/// possibly made so by the moves above) is dropped. Otherwise a quantifier
/// stops at an atom, a proposition, an `ite` whose condition mentions its
/// variable, or a quantifier of the other kind.
pub fn miniscope<'id>(ctx: &mut Context<'id>, formula: Formula<'id>) -> Formula<'id> {
    let up = |ctx: &mut Context<'id>, e: Expr<'id>| match ctx.node(e.id()).clone() {
        SExprNode::Exists(name, typ, body) => {
            let id = push_down(ctx, Binder::new(Quantifier::Exists, name, typ), body);
            ctx.id_to_expr_pub(id)
        }
        SExprNode::Forall(name, typ, body) => {
            let id = push_down(ctx, Binder::new(Quantifier::Forall, name, typ), body);
            ctx.id_to_expr_pub(id)
        }
        _ => e,
    };
    rewrite_formula(ctx, &up, formula)
}

/// A quantifier being moved inward.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
struct Binder {
    quantifier: Quantifier,
    name: String,
    typ: TypFo,
}

impl Binder {
    fn new(quantifier: Quantifier, name: String, typ: TypFo) -> Self {
        Self {
            quantifier,
            name,
            typ,
        }
    }

    fn dual(&self) -> Self {
        Self {
            quantifier: self.quantifier.dual(),
            ..self.clone()
        }
    }

    /// `self` over `body`.
    fn over(&self, ctx: &mut Context<'_>, body: ExprId) -> ExprId {
        let (name, typ) = (self.name.clone(), self.typ);
        ctx.intern_node(match self.quantifier {
            Quantifier::Exists => SExprNode::Exists(name, typ, body),
            Quantifier::Forall => SExprNode::Forall(name, typ, body),
        })
    }

    /// Does this quantifier distribute over the junction?
    fn distributes(&self, junction: Junction) -> bool {
        matches!(
            (self.quantifier, junction),
            (Quantifier::Exists, Junction::Or) | (Quantifier::Forall, Junction::And)
        )
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Junction {
    And,
    Or,
}

impl Junction {
    fn build(self, ctx: &mut Context<'_>, parts: Vec<ExprId>) -> ExprId {
        match (parts.as_slice(), self) {
            ([only], _) => *only,
            (_, Self::And) => ctx.intern_node(SExprNode::And(parts)),
            (_, Self::Or) => ctx.intern_node(SExprNode::Or(parts)),
        }
    }
}

/// A part of a junction once the quantifier has been moved in.
enum Part {
    /// The next child result: the quantifier moved into this part.
    Pushed,
    /// A part that does not mention the variable, moved out of scope.
    Kept(ExprId),
}

/// How a node is rebuilt from its children's results.
enum Plan {
    Not,
    Junction(Junction, Vec<Part>),
    /// An `ite` with this condition (out of scope) over the two results.
    Ite(ExprId),
    /// The quantifier this one moved past, over the result: unless the
    /// result is just `stuck` (the quantifier went no further), in which
    /// case `unmoved`, the original formula, is kept.
    Under {
        inner: Binder,
        stuck: ExprId,
        unmoved: ExprId,
    },
}

/// `binder` over `body`, moved inward.
fn push_down<'id>(ctx: &mut Context<'id>, binder: Binder, body: ExprId) -> ExprId {
    memo_dfs(
        ctx,
        (binder, body),
        |ctx, (binder, id)| expand(ctx, binder, *id),
        |ctx, plan, values| combine(ctx, plan, values),
    )
}

/// `body` with the variable of the binder around it (index 0, which does
/// not occur) removed.
fn out_of_scope(ctx: &mut Context<'_>, body: ExprId) -> ExprId {
    rename_vars(ctx, body, |i| i.saturating_sub(1))
}

fn expand<'id>(
    ctx: &mut Context<'id>,
    binder: &Binder,
    id: ExprId,
) -> Step<(Binder, ExprId), ExprId, Plan> {
    if !ctx.has_free_var(id, 0) {
        return Step::Done(out_of_scope(ctx, id));
    }
    match ctx.node(id).clone() {
        SExprNode::Not(f) => Step::Children(vec![(binder.dual(), f)], Plan::Not),
        SExprNode::And(fs) => junction(ctx, binder, Junction::And, fs),
        SExprNode::Or(fs) => junction(ctx, binder, Junction::Or, fs),
        // `id` is a formula, so this is a formula `ite`.
        SExprNode::Ite(c, t, e) if !ctx.has_free_var(c, 0) => {
            let c = out_of_scope(ctx, c);
            Step::Children(vec![(binder.clone(), t), (binder.clone(), e)], Plan::Ite(c))
        }
        SExprNode::Exists(name, typ, body) if binder.quantifier == Quantifier::Exists => {
            let inner = Binder::new(Quantifier::Exists, name, typ);
            under(ctx, binder, inner, id, body)
        }
        SExprNode::Forall(name, typ, body) if binder.quantifier == Quantifier::Forall => {
            let inner = Binder::new(Quantifier::Forall, name, typ);
            under(ctx, binder, inner, id, body)
        }
        _ => Step::Done(binder.over(ctx, id)),
    }
}

/// Move `binder` past `inner` (of the same kind), the quantifier of `id`
/// with body `body`: swapping the two variables makes `binder`'s the
/// innermost.
fn under<'id>(
    ctx: &mut Context<'id>,
    binder: &Binder,
    inner: Binder,
    id: ExprId,
    body: ExprId,
) -> Step<(Binder, ExprId), ExprId, Plan> {
    let swapped = swap_innermost_vars(ctx, body);
    let stuck = binder.over(ctx, swapped);
    let unmoved = binder.over(ctx, id);
    Step::Children(
        vec![(binder.clone(), swapped)],
        Plan::Under {
            inner,
            stuck,
            unmoved,
        },
    )
}

fn junction<'id>(
    ctx: &mut Context<'id>,
    binder: &Binder,
    junction: Junction,
    parts: Vec<ExprId>,
) -> Step<(Binder, ExprId), ExprId, Plan> {
    let mentions = parts.iter().filter(|&&p| ctx.has_free_var(p, 0)).count();
    let distribute = binder.distributes(junction) || mentions <= 1;
    let mut children = Vec::new();
    let mut plan = Vec::new();
    let mut scoped = Vec::new();
    for part in parts {
        if !ctx.has_free_var(part, 0) {
            plan.push(Part::Kept(out_of_scope(ctx, part)));
        } else if distribute {
            children.push((binder.clone(), part));
            plan.push(Part::Pushed);
        } else {
            // The quantifier stays over these parts, all in one place: that
            // of the first of them.
            if scoped.is_empty() {
                plan.push(Part::Pushed);
            }
            scoped.push(part);
        }
    }
    if !scoped.is_empty() {
        let body = junction.build(ctx, scoped);
        let quantified = binder.over(ctx, body);
        // Already as far in as it goes.
        return Step::Done(
            junction.build(
                ctx,
                plan.into_iter()
                    .map(|p| match p {
                        Part::Pushed => quantified,
                        Part::Kept(k) => k,
                    })
                    .collect(),
            ),
        );
    }
    Step::Children(children, Plan::Junction(junction, plan))
}

fn combine(ctx: &mut Context<'_>, plan: Plan, values: Vec<ExprId>) -> ExprId {
    let mut values = values.into_iter();
    let mut next = || {
        #[expect(
            clippy::expect_used,
            reason = "memo_dfs gives each plan one value per child it asked for"
        )]
        values.next().expect("miniscope: a value for each child")
    };
    match plan {
        Plan::Not => {
            let f = next();
            ctx.intern_node(SExprNode::Not(f))
        }
        Plan::Junction(junction, parts) => {
            let parts = parts
                .into_iter()
                .map(|p| match p {
                    Part::Pushed => next(),
                    Part::Kept(k) => k,
                })
                .collect();
            junction.build(ctx, parts)
        }
        Plan::Ite(c) => {
            let (t, e) = (next(), next());
            ctx.intern_node(SExprNode::Ite(c, t, e))
        }
        Plan::Under {
            inner,
            stuck,
            unmoved,
        } => {
            let body = next();
            if body == stuck {
                // Swapping the quantifiers would gain nothing.
                unmoved
            } else {
                inner.over(ctx, body)
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use proptest::prelude::*;

    use super::*;
    use crate::syntax::testing::{formula, model, with_fixture, Domains, FormulaR, ModelR};
    use crate::syntax::traverse::visit;

    /// Why a quantifier over `body` (binding its variable 0) could move
    /// further in, if it could: its variable does not occur, or `body` is
    /// a negation, a junction it distributes over, a junction with a part
    /// that does not mention it, an `ite` whose condition does not mention
    /// it, or a quantifier of the same kind that it could move past and
    /// then further in.
    fn movable(
        ctx: &mut Context<'_>,
        quantifier: Quantifier,
        body: ExprId,
    ) -> Option<&'static str> {
        let mentions = |ctx: &Context<'_>, part: ExprId| ctx.has_free_var(part, 0);
        if !mentions(ctx, body) {
            return Some("vacuous");
        }
        match ctx.node(body).clone() {
            SExprNode::Not(_) => Some("over a negation"),
            SExprNode::And(parts) | SExprNode::Or(parts) => {
                let junction = if matches!(ctx.node(body), SExprNode::And(_)) {
                    Junction::And
                } else {
                    Junction::Or
                };
                let distributes = matches!(
                    (quantifier, junction),
                    (Quantifier::Exists, Junction::Or) | (Quantifier::Forall, Junction::And)
                );
                if distributes {
                    Some("over a junction it distributes over")
                } else if !parts.iter().all(|&p| mentions(ctx, p)) {
                    Some("over a part without its variable")
                } else {
                    None
                }
            }
            SExprNode::Ite(c, _, _) if !mentions(ctx, c) => Some("over an ite"),
            SExprNode::Exists(_, _, inner) if quantifier == Quantifier::Exists => {
                past(ctx, quantifier, inner)
            }
            SExprNode::Forall(_, _, inner) if quantifier == Quantifier::Forall => {
                past(ctx, quantifier, inner)
            }
            _ => None,
        }
    }

    /// Why a quantifier could move past one of the same kind with body
    /// `inner`, and then further in.
    fn past(ctx: &mut Context<'_>, quantifier: Quantifier, inner: ExprId) -> Option<&'static str> {
        let swapped = swap_innermost_vars(ctx, inner);
        movable(ctx, quantifier, swapped)
            .map(|_| "over a quantifier of the same kind it could move past")
    }

    /// Does every quantifier of `f` sit as far in as [`miniscope`] moves
    /// it (see [`movable`])?
    fn is_miniscoped(ctx: &mut Context<'_>, f: Formula<'_>) -> Result<(), String> {
        let mut binders = Vec::new();
        visit(ctx, f.id, |id| match *ctx.node(id) {
            SExprNode::Exists(_, _, body) => binders.push((id, Quantifier::Exists, body)),
            SExprNode::Forall(_, _, body) => binders.push((id, Quantifier::Forall, body)),
            _ => {}
        });
        for (id, quantifier, body) in binders {
            if let Some(why) = movable(ctx, quantifier, body) {
                return Err(format!("{why}: {}", ctx.display(ctx.id_to_expr_pub(id))));
            }
        }
        Ok(())
    }

    /// Check that miniscoping `phi`, or its prenex form if `from_prenex`,
    /// gives a formula equivalent to `phi` at `m`, with every quantifier as
    /// far in as it goes.
    fn check(
        phi: &FormulaR,
        m: &ModelR,
        domains: Domains,
        from_prenex: bool,
    ) -> Result<(), TestCaseError> {
        with_fixture(|fx| {
            fx.domains = domains;
            let phi = fx.formula(phi);
            let m = fx.model(m);
            let input = if from_prenex {
                crate::syntax::transform::prenex(&mut fx.ctx, phi)
                    .map_err(|e| TestCaseError::fail(e.to_string()))?
            } else {
                phi
            };
            let result = miniscope(&mut fx.ctx, input);
            is_miniscoped(&mut fx.ctx, result).map_err(TestCaseError::fail)?;
            prop_assert_eq!(fx.holds(&m, result), fx.holds(&m, phi));
            Ok(())
        })
    }

    fn int_var<'id>(ctx: &mut Context<'id>, i: u32) -> crate::syntax::ArithTerm<'id> {
        crate::syntax::testing::arith(ctx.mk_var(i, TypFo::Int))
    }

    /// `exists x. exists y. x <= y && y <= 0` becomes
    /// `exists y. (exists x. x <= y) && y <= 0`: the quantifier on `x` moves
    /// past the one on `y`, and into the only conjunct that mentions `x`.
    #[test]
    fn quantifiers_move_past_their_own_kind() -> Result<(), TestCaseError> {
        with_fixture(|fx| {
            let ctx = &mut fx.ctx;
            let (y, x, zero) = (int_var(ctx, 0), int_var(ctx, 1), ctx.mk_zero());
            let x_le_y = ctx.mk_leq(x, y);
            let y_le_0 = ctx.mk_leq(y, zero);
            let both = ctx.mk_and(&[x_le_y, y_le_0]);
            let inner = ctx.mk_exists("y", TypFo::Int, both)?;
            let phi = ctx.mk_exists("x", TypFo::Int, inner)?;

            let (x, y) = (int_var(ctx, 0), int_var(ctx, 1));
            let x_le_y = ctx.mk_leq(x, y);
            let some_x = ctx.mk_exists("x", TypFo::Int, x_le_y)?;
            let y = int_var(ctx, 0);
            let y_le_0 = ctx.mk_leq(y, zero);
            let body = ctx.mk_and(&[some_x, y_le_0]);
            let expected = ctx.mk_exists("y", TypFo::Int, body)?;
            prop_assert_eq!(miniscope(ctx, phi), expected);
            prop_assert!(is_miniscoped(ctx, phi).is_err());
            Ok(())
        })
    }

    proptest! {
        /// `miniscope` preserves meaning.
        #[test]
        fn miniscope_is_equivalent(phi in formula(), m in model()) {
            check(&phi, &m, Domains::Full, false)?;
        }

        /// The same with quantifiers over small domains, where formulas with
        /// more quantifiers can be evaluated.
        #[test]
        fn miniscope_is_equivalent_on_small_domains(phi in formula(), m in model()) {
            check(&phi, &m, Domains::Small, false)?;
        }

        /// Miniscoping undoes [`prenex`](crate::syntax::transform::prenex):
        /// from the prenex form, with its long quantifier prefix, it gives a
        /// formula equivalent to the original with every quantifier pushed
        /// in.
        #[test]
        fn miniscope_of_prenex_is_equivalent(phi in formula(), m in model()) {
            check(&phi, &m, Domains::Small, true)?;
        }

        /// Every quantifier ends up as far in as it goes (checked by every
        /// test that uses `check`), so a second pass changes nothing.
        #[test]
        fn miniscope_pushes_quantifiers_in(phi in formula()) {
            with_fixture(|fx| {
                let phi = fx.formula(&phi);
                let once = miniscope(&mut fx.ctx, phi);
                is_miniscoped(&mut fx.ctx, once).map_err(TestCaseError::fail)?;
                prop_assert_eq!(miniscope(&mut fx.ctx, once), once);
                Ok(())
            })?;
        }

        /// `miniscope` introduces no free variable or symbol.
        #[test]
        fn miniscope_preserves_free_vars_and_symbols(phi in formula()) {
            with_fixture(|fx| {
                let phi = fx.formula(&phi);
                let result = miniscope(&mut fx.ctx, phi);
                let (Ok(before), Ok(after)) = (fx.ctx.free_vars(phi), fx.ctx.free_vars(result))
                else {
                    return Err(TestCaseError::fail("ill-typed variables"));
                };
                for (i, typ) in after {
                    prop_assert_eq!(before.get(&i), Some(&typ), "variable {}", i);
                }
                prop_assert!(fx.ctx.symbols(result).is_subset(&fx.ctx.symbols(phi)));
                Ok(())
            })?;
        }
    }
}
