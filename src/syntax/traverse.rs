//! Shared, memoised traversals over the hash-consed expression DAG.
//!
//! Expressions are DAGs: a subterm may be shared by many parents. A naive
//! recursive traversal revisits a shared subterm once per path to it, which is
//! exponential in the worst case. Every traversal here therefore memoises on
//! the node id. When the result depends on the number of enclosing binders,
//! it memoises on `(node id, binder depth)`.

use hashbrown::{HashMap, HashSet};

use super::context::Context;
use super::expr::{ExprId, SExprNode};

/// Visit every distinct node reachable from `root` once, calling `f` on each.
pub(crate) fn visit<'id>(ctx: &Context<'id>, root: ExprId, mut f: impl FnMut(ExprId)) {
    let mut seen = HashSet::new();
    let mut stack = vec![root];
    while let Some(id) = stack.pop() {
        if seen.insert(id) {
            f(id);
            ctx.node(id).for_each_child(|c| stack.push(c));
        }
    }
}

/// Memoised answers to "does this expression contain a quantifier
/// anywhere, including inside terms?".
#[derive(Debug, Default)]
pub(crate) struct Quantified(HashMap<ExprId, bool>);

impl Quantified {
    /// Whether `root` contains a quantifier.
    pub(crate) fn contains(&mut self, ctx: &Context<'_>, root: ExprId) -> bool {
        let memo = &mut self.0;
        let mut stack = vec![(root, false)];
        while let Some((id, children_done)) = stack.pop() {
            if memo.contains_key(&id) {
                continue;
            }
            let node = ctx.node(id);
            if node.is_binder() {
                memo.insert(id, true);
            } else if children_done {
                let mut any = false;
                node.for_each_child(|c| any |= memo.get(&c).copied().unwrap_or(false));
                memo.insert(id, any);
            } else {
                stack.push((id, true));
                node.for_each_child(|c| stack.push((c, false)));
            }
        }
        memo.get(&root).copied().unwrap_or(false)
    }
}

/// What [`memo_dfs`] should do with a key: it already has a value, or its
/// value is computed by `combine` from the values of `children`, with the
/// `plan` that `expand` chose.
pub(crate) enum Step<K, V, P> {
    Done(V),
    Children(Vec<K>, P),
}

/// Memoised depth-first evaluation over a DAG of keys, using an explicit
/// stack instead of recursion (so deep expressions cannot overflow the call
/// stack).
///
/// Each key is evaluated once: `expand` either gives its value directly or
/// lists the keys it depends on, and `combine` then computes its value from
/// theirs (in the listed order). `state` is threaded through both, for
/// example a context that both need to modify. The key graph must be acyclic.
///
/// The first `Err` returned by `expand` or `combine` stops the traversal
/// immediately: neither is called again, and the error is returned.
pub(crate) fn try_memo_dfs<S, K, V, P, E>(
    state: &mut S,
    root: K,
    mut expand: impl FnMut(&mut S, &K) -> Result<Step<K, V, P>, E>,
    mut combine: impl FnMut(&mut S, P, Vec<V>) -> Result<V, E>,
) -> Result<V, E>
where
    K: Clone + Eq + std::hash::Hash,
    V: Clone,
{
    enum Frame<K, P> {
        Enter(K),
        Exit(K, Vec<K>, P),
    }
    let mut memo: HashMap<K, V> = HashMap::new();
    let root_key = root.clone();
    let mut stack = vec![Frame::Enter(root)];
    while let Some(frame) = stack.pop() {
        match frame {
            Frame::Enter(key) => {
                if memo.contains_key(&key) {
                    continue;
                }
                match expand(state, &key)? {
                    Step::Done(value) => {
                        memo.insert(key, value);
                    }
                    Step::Children(children, plan) => {
                        let pending: Vec<Frame<K, P>> =
                            children.iter().rev().cloned().map(Frame::Enter).collect();
                        stack.push(Frame::Exit(key, children, plan));
                        stack.extend(pending);
                    }
                }
            }
            Frame::Exit(key, children, plan) => {
                // Every child was entered after this frame was pushed, so all
                // of them have values by now.
                let values: Vec<V> = children
                    .iter()
                    .filter_map(|c| memo.get(c).cloned())
                    .collect();
                debug_assert_eq!(values.len(), children.len());
                let value = combine(state, plan, values)?;
                memo.insert(key, value);
            }
        }
    }
    #[expect(
        clippy::expect_used,
        reason = "the root is the first key entered, so it has a value once the stack is empty"
    )]
    Ok(memo
        .remove(&root_key)
        .expect("memo_dfs: root was evaluated"))
}

/// [`try_memo_dfs`] for traversals that cannot fail.
pub(crate) fn memo_dfs<S, K, V, P>(
    state: &mut S,
    root: K,
    mut expand: impl FnMut(&mut S, &K) -> Step<K, V, P>,
    mut combine: impl FnMut(&mut S, P, Vec<V>) -> V,
) -> V
where
    K: Clone + Eq + std::hash::Hash,
    V: Clone,
{
    let Ok(value) = try_memo_dfs::<_, _, _, _, std::convert::Infallible>(
        state,
        root,
        |s, k| Ok(expand(s, k)),
        |s, p, vs| Ok(combine(s, p, vs)),
    );
    value
}

/// Re-intern `template` with its children replaced, in order, by `values`.
///
/// `values` must have exactly one entry per child, of a sort and type
/// compatible with the child it replaces (see [`Context::intern_node`]).
pub(crate) fn rebuild<'id>(
    ctx: &mut Context<'id>,
    template: SExprNode<'id>,
    values: Vec<ExprId>,
) -> ExprId {
    let mut values = values.into_iter();
    let node = template.map_children(|old| {
        let new = values.next();
        debug_assert!(new.is_some(), "rebuild: fewer values than children");
        new.unwrap_or(old)
    });
    debug_assert!(
        values.next().is_none(),
        "rebuild: more values than children"
    );
    ctx.intern_node(node)
}

/// Rebuild the expression rooted at `root` bottom-up, tracking binder depth.
///
/// At each node `hook(ctx, depth, id)` is consulted first. If it returns
/// `Some(new)`, the node is replaced by `new` and its children are not
/// visited. If it returns `None`, the children are rebuilt, with `depth`
/// incremented under quantifiers, and the node is re-interned and passed to
/// `check`. The first error from `hook` or `check` stops the traversal
/// immediately (see [`try_memo_dfs`]).
///
/// Results are memoised on `(id, depth)`, so `hook` must be deterministic.
/// Nothing else is checked: a replacement must have a type that is a
/// subtype of the replaced node's, and its free variables must already be
/// relative to `depth` (that is, shifted past the enclosing binders).
pub(crate) fn map_with_depth<'id, E>(
    ctx: &mut Context<'id>,
    root: ExprId,
    hook: &mut impl FnMut(&mut Context<'id>, u32, ExprId) -> Result<Option<ExprId>, E>,
    check: &mut impl FnMut(&Context<'id>, ExprId) -> Result<(), E>,
) -> Result<ExprId, E> {
    try_memo_dfs(
        ctx,
        (root, 0_u32),
        |ctx, &(id, depth)| {
            Ok(match hook(ctx, depth, id)? {
                Some(replacement) => Step::Done(replacement),
                None => {
                    let node = ctx.node(id).clone();
                    let child_depth = if node.is_binder() { depth + 1 } else { depth };
                    let mut children = Vec::new();
                    node.for_each_child(|c| children.push((c, child_depth)));
                    Step::Children(children, node)
                }
            })
        },
        |ctx, node, values| {
            let id = rebuild(ctx, node, values);
            check(ctx, id)?;
            Ok(id)
        },
    )
}

#[cfg(test)]
mod tests {
    use proptest::prelude::*;

    use crate::linalg::affine::linterm_of;
    use crate::syntax::testing::{arith, with_fixture};
    use crate::syntax::transform::nnf;
    use crate::syntax::{rewrite, substitute, substitute_const, Expr, TypFo};

    /// Every traversal handles expressions far deeper than the call stack
    /// would allow recursively (tests run on 2 MiB threads).
    #[test]
    fn traversals_handle_deep_expressions() -> Result<(), TestCaseError> {
        const DEPTH: usize = 20_000;
        with_fixture(|fx| {
            let (Some(&x), Some(&p)) = (fx.ints.first(), fx.props.first()) else {
                return Err(TestCaseError::fail("fixture has too few symbols"));
            };
            let x_sym = x;
            let x = fx.arith_const(x);
            let p = crate::syntax::testing::as_formula(fx.constant(p));
            let two = fx.ctx.mk_int(2);
            // t = (...((x + x) / 2 + x) / 2 ...): linear, depth 2 * DEPTH.
            let mut t = x;
            for _ in 0..DEPTH {
                let sum = fx.ctx.mk_add(&[t, x]);
                t = fx.ctx.mk_div(sum, two);
            }
            // phi = exists v. ((... (t <= v) && p) || p ...), depth 2 * DEPTH.
            let v = arith(fx.ctx.mk_var(0, TypFo::Int));
            let mut phi = fx.ctx.mk_leq(t, v);
            for i in 0..DEPTH {
                phi = if i % 2 == 0 {
                    fx.ctx.mk_and(&[phi, p])
                } else {
                    fx.ctx.mk_or(&[phi, p])
                };
            }
            let phi = fx.ctx.mk_exists("v", TypFo::Int, phi)?;
            let e: Expr<'_> = phi.into();

            prop_assert!(fx.ctx.size(e) > 2 * DEPTH);
            prop_assert!(fx.ctx.is_closed(e));
            prop_assert!(!fx.ctx.symbols(e).is_empty());
            prop_assert!(linterm_of(&fx.ctx, t).is_ok());
            let zero: Expr<'_> = fx.ctx.mk_int(0).into();
            prop_assert_eq!(substitute(&mut fx.ctx, &|_, _| zero, e)?, e);
            // Only `x` (Int) and `p` (Bool) occur: replace `x` by 0.
            let p_expr: Expr<'_> = p.into();
            let c = substitute_const(&mut fx.ctx, &|s| if s == x_sym { zero } else { p_expr }, e)?;
            prop_assert_ne!(c, e);
            prop_assert_eq!(
                rewrite(&mut fx.ctx, Some(&|_, e| e), Some(&|_, e| e), e)?,
                e
            );
            let not_phi = fx.ctx.mk_not(phi);
            let _ = nnf(&mut fx.ctx, not_phi);
            prop_assert!(fx.ctx.display(e).to_string().len() > 2 * DEPTH);
            Ok(())
        })
    }
}
