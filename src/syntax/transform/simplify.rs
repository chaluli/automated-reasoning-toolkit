//! Syntactic simplifications, as in SRK's `srkSimplify`: flattening
//! junctions, eliminating term `ite`s, purification, eliminating `floor`,
//! and partitioning implicants. (Simplifications that need a solver are in
//! [`crate::smt::simplify`].)

use std::cell::RefCell;
use std::fmt;

use hashbrown::HashMap;

use crate::syntax::context::Context;
use crate::syntax::expr::{ArithTerm, Expr, ExprId, Formula, SExprNode};
use crate::syntax::substitution::{rewrite, rewrite_formula};
use crate::syntax::symbol::{Symbol, SymbolMap};
use crate::syntax::traverse::{map_with_depth, visit};
use crate::syntax::types::{Typ, TypFo};

/// `formula` with nested junctions merged: an `&&` directly under an `&&`
/// is replaced by its conjuncts, and likewise for `||`, everywhere
/// (including under quantifiers and inside terms). The result is
/// equivalent to `formula`.
pub fn flatten<'id>(ctx: &mut Context<'id>, formula: Formula<'id>) -> Formula<'id> {
    let up = |ctx: &mut Context<'id>, e: Expr<'id>| {
        let node = match ctx.node(e.id()) {
            SExprNode::And(parts) => {
                SExprNode::And(splice(ctx, parts, |n| matches!(n, SExprNode::And(_))))
            }
            SExprNode::Or(parts) => {
                SExprNode::Or(splice(ctx, parts, |n| matches!(n, SExprNode::Or(_))))
            }
            _ => return e,
        };
        let id = ctx.intern_node(node);
        ctx.id_to_expr_pub(id)
    };
    rewrite_formula(ctx, &up, formula)
}

/// `parts`, with the parts of each one that is `nested` in its place.
fn splice(
    ctx: &Context<'_>,
    parts: &[ExprId],
    nested: impl Fn(&SExprNode<'_>) -> bool,
) -> Vec<ExprId> {
    let mut spliced = Vec::with_capacity(parts.len());
    for &part in parts {
        match ctx.node(part) {
            SExprNode::And(inner) | SExprNode::Or(inner) if nested(ctx.node(part)) => {
                spliced.extend_from_slice(inner);
            }
            _ => spliced.push(part),
        }
    }
    spliced
}

/// `formula` with no `ite` terms (arithmetic or array): each atom
/// `A[ite(c, t, e)]` is expanded to `(c && A[t]) || (!c && A[e])`. Formula
/// `ite`s are kept. The result is equivalent to `formula`, and can be
/// exponentially larger.
pub fn eliminate_ite<'id>(ctx: &mut Context<'id>, formula: Formula<'id>) -> Formula<'id> {
    let up = |ctx: &mut Context<'id>, e: Expr<'id>| {
        if is_atom(ctx.node(e.id())) {
            let id = expand_ites(ctx, e.id());
            ctx.id_to_expr_pub(id)
        } else {
            e
        }
    };
    rewrite_formula(ctx, &up, formula)
}

/// Is `node` an atom whose arguments may be terms: a comparison, an array
/// equation, or a predicate applied to arguments?
fn is_atom(node: &SExprNode<'_>) -> bool {
    match node {
        SExprNode::Eq(..) | SExprNode::Leq(..) | SExprNode::Lt(..) | SExprNode::ArrEq(..) => true,
        SExprNode::App(_, args) => !args.is_empty(),
        _ => false,
    }
}

fn is_formula(ctx: &Context<'_>, id: ExprId) -> bool {
    matches!(ctx.id_to_expr_pub(id), Expr::Formula(_))
}

/// The atom `atom`, whose formula arguments have no `ite` terms, expanded
/// by cases on the `ite` terms in its term arguments.
fn expand_ites(ctx: &mut Context<'_>, atom: ExprId) -> ExprId {
    let Some(ite) = term_ite(ctx, atom) else {
        return atom;
    };
    let SExprNode::Ite(c, t, e) = *ctx.node(ite) else {
        return atom;
    };
    let then_ = expand_ites_with(ctx, atom, ite, t);
    let else_ = expand_ites_with(ctx, atom, ite, e);
    let not_c = ctx.intern_node(SExprNode::Not(c));
    let then_case = ctx.intern_node(SExprNode::And(vec![c, then_]));
    let else_case = ctx.intern_node(SExprNode::And(vec![not_c, else_]));
    ctx.intern_node(SExprNode::Or(vec![then_case, else_case]))
}

/// `atom` with the term `ite` replaced by `branch`, then expanded.
fn expand_ites_with(ctx: &mut Context<'_>, atom: ExprId, ite: ExprId, branch: ExprId) -> ExprId {
    // Terms have no binders outside their formula arguments, which contain
    // no `ite` term, so every occurrence of `ite` is at depth 0.
    let replaced = map_with_depth(
        ctx,
        atom,
        &mut |_, _, id| Ok::<_, std::convert::Infallible>((id == ite).then_some(branch)),
        &mut |_, _| Ok(()),
    );
    let Ok(replaced) = replaced;
    expand_ites(ctx, replaced)
}

/// An `ite` term among the term arguments of `atom` (not inside a formula
/// argument), if there is one.
fn term_ite(ctx: &Context<'_>, atom: ExprId) -> Option<ExprId> {
    let mut stack = Vec::new();
    // Terms are DAGs: visit each shared subterm once.
    let mut seen = std::collections::HashSet::new();
    ctx.node(atom).for_each_child(|c| stack.push(c));
    while let Some(id) = stack.pop() {
        if !seen.insert(id) || is_formula(ctx, id) {
            continue;
        }
        if matches!(ctx.node(id), SExprNode::Ite(..)) {
            return Some(id);
        }
        ctx.node(id).for_each_child(|c| stack.push(c));
    }
    None
}

/// An application or `floor` whose arguments mention a de Bruijn variable,
/// which [`purify`] and [`eliminate_floor`] cannot replace by a constant.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct BoundArgumentError {
    /// The application or `floor` term, displayed.
    pub term: String,
}

impl fmt::Display for BoundArgumentError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "cannot abstract {}: it mentions a bound variable",
            self.term
        )
    }
}

impl std::error::Error for BoundArgumentError {}

/// Check that every node of `root` that `selected` picks is closed.
fn check_closed(
    ctx: &Context<'_>,
    root: ExprId,
    selected: impl Fn(&SExprNode<'_>) -> bool,
) -> Result<(), BoundArgumentError> {
    let mut open = None;
    visit(ctx, root, |id| {
        if open.is_none() && selected(ctx.node(id)) && !ctx.id_vars(id).is_empty() {
            open = Some(id);
        }
    });
    match open {
        Some(id) => Err(BoundArgumentError {
            term: ctx.display(ctx.id_to_expr_pub(id)).to_string(),
        }),
        None => Ok(()),
    }
}

/// Replace each distinct node of `expr` that `abstracted` gives a name for
/// by a fresh constant of its type with that name, bottom-up. Returns the
/// result and the map from each fresh constant to the node it replaced,
/// whose own such nodes have been replaced in turn. The nodes must be
/// closed.
fn abstract_nodes<'id>(
    ctx: &mut Context<'id>,
    expr: Expr<'id>,
    abstracted: impl Fn(&Context<'id>, Expr<'id>) -> Option<String>,
) -> (Expr<'id>, SymbolMap<'id, Expr<'id>>) {
    let table: RefCell<HashMap<ExprId, Symbol<'id>>> = RefCell::new(HashMap::new());
    let up = |ctx: &mut Context<'id>, e: Expr<'id>| {
        let Some(name) = abstracted(ctx, e) else {
            return e;
        };
        let sym = *table.borrow_mut().entry(e.id()).or_insert_with(|| {
            let typ = Typ::from(ctx.expr_typ(e));
            ctx.mk_symbol(&name, typ)
        });
        // A fresh constant of the node's own type.
        ctx.mk_const(sym).unwrap_or(e)
    };
    let result = rewrite(ctx, None, Some(&up), expr).unwrap_or(expr);
    let map = table
        .into_inner()
        .into_iter()
        .map(|(id, sym)| (sym, ctx.id_to_expr_pub(id)))
        .collect();
    (result, map)
}

/// Purify `expr`: replace each application of a function symbol to
/// arguments by a fresh constant, and return the result and a map from
/// each fresh constant to the application it replaced (whose arguments are
/// purified in turn).
///
/// Substituting the map back into the result until no fresh constant
/// remains gives `expr`.
///
/// # Errors
///
/// Returns [`BoundArgumentError`] if the arguments of an application mention
/// a de Bruijn variable (bound in `expr` or free).
pub fn purify<'id>(
    ctx: &mut Context<'id>,
    expr: Expr<'id>,
) -> Result<(Expr<'id>, SymbolMap<'id, Expr<'id>>), BoundArgumentError> {
    let is_app = |n: &SExprNode<'_>| matches!(n, SExprNode::App(_, args) if !args.is_empty());
    check_closed(ctx, expr.id(), is_app)?;
    Ok(abstract_nodes(ctx, expr, |ctx, e| match ctx.node(e.id()) {
        SExprNode::App(f, args) if !args.is_empty() => Some(ctx.show_symbol(*f).to_string()),
        _ => None,
    }))
}

/// `formula` without `floor`: each distinct `floor(t)` of a real term `t`
/// is replaced by a fresh `Int` constant `s`, constrained by
/// `s <= t < s + 1`; `floor(t)` of an integer term `t` is replaced by `t`.
/// Returns the result and the map from each fresh constant `s` to its `t`
/// (with its own `floor`s replaced in turn).
///
/// The result is equisatisfiable with `formula`: its models are those of
/// `formula` with each `s` set to `floor(t)`.
///
/// # Errors
///
/// Returns [`BoundArgumentError`] if the argument of a `floor` mentions a de
/// Bruijn variable (bound in `formula` or free).
pub fn eliminate_floor<'id>(
    ctx: &mut Context<'id>,
    formula: Formula<'id>,
) -> Result<(Formula<'id>, SymbolMap<'id, ArithTerm<'id>>), BoundArgumentError> {
    check_closed(ctx, formula.id, |n| matches!(n, SExprNode::Floor(_)))?;
    // Integer floors first, so that only real ones remain.
    let up = |ctx: &mut Context<'id>, e: Expr<'id>| match *ctx.node(e.id()) {
        SExprNode::Floor(t) if ctx.expr_typ(ctx.id_to_expr_pub(t)) == TypFo::Int => {
            ctx.id_to_expr_pub(t)
        }
        _ => e,
    };
    let formula = rewrite_formula(ctx, &up, formula);
    let (result, map) = abstract_nodes(ctx, formula.into(), |ctx, e| {
        matches!(ctx.node(e.id()), SExprNode::Floor(_)).then(|| "floor".to_string())
    });
    let Expr::Formula(result) = result else {
        // Unreachable: abstracting terms keeps a formula a formula.
        return Ok((formula, SymbolMap::new()));
    };
    let mut conjuncts = vec![result];
    let mut arguments = SymbolMap::new();
    for (sym, floor) in map {
        let SExprNode::Floor(t) = *ctx.node(floor.id()) else {
            continue;
        };
        let Expr::ArithTerm(t) = ctx.id_to_expr_pub(t) else {
            continue;
        };
        let Ok(Expr::ArithTerm(s)) = ctx.mk_const(sym) else {
            continue;
        };
        let one = ctx.mk_one();
        let s_plus_one = ctx.mk_add(&[s, one]);
        conjuncts.push(ctx.mk_leq(s, t));
        conjuncts.push(ctx.mk_lt(t, s_plus_one));
        arguments.insert(sym, t);
    }
    Ok((ctx.mk_and(&conjuncts), arguments))
}

/// Partition `literals` into groups that share no symbols: two literals are
/// in the same group if a chain of literals, each sharing a symbol with the
/// next, connects them. Literals without symbols form a group of their own,
/// which comes first. No group is empty. Groups, and the literals within
/// each, keep the order of `literals` (groups by their first literal).
pub fn partition_implicant<'id>(
    ctx: &Context<'id>,
    literals: &[Formula<'id>],
) -> Vec<Vec<Formula<'id>>> {
    let symbols: Vec<Vec<Symbol<'id>>> = literals
        .iter()
        .map(|&l| ctx.symbols(l).into_iter().collect())
        .collect();
    let mut sets = DisjointSets::default();
    for syms in &symbols {
        if let Some((&first, rest)) = syms.split_first() {
            for &s in rest {
                sets.union(first, s);
            }
        }
    }
    let mut ground = Vec::new();
    let mut groups: Vec<Vec<Formula<'id>>> = Vec::new();
    let mut group_of: HashMap<Symbol<'id>, usize> = HashMap::new();
    for (&literal, syms) in literals.iter().zip(&symbols) {
        let Some(&first) = syms.first() else {
            ground.push(literal);
            continue;
        };
        let root = sets.find(first);
        let index = *group_of.entry(root).or_insert_with(|| {
            groups.push(Vec::new());
            groups.len() - 1
        });
        if let Some(group) = groups.get_mut(index) {
            group.push(literal);
        }
    }
    if !ground.is_empty() {
        groups.insert(0, ground);
    }
    groups
}

/// Union-find over symbols.
#[derive(Default)]
struct DisjointSets<'id> {
    parent: HashMap<Symbol<'id>, Symbol<'id>>,
}

impl<'id> DisjointSets<'id> {
    fn find(&mut self, s: Symbol<'id>) -> Symbol<'id> {
        let mut root = s;
        while let Some(&p) = self.parent.get(&root) {
            if p == root {
                break;
            }
            root = p;
        }
        // Path compression.
        let mut s = s;
        while s != root {
            let next = self.parent.get(&s).copied().unwrap_or(root);
            self.parent.insert(s, root);
            s = next;
        }
        root
    }

    fn union(&mut self, a: Symbol<'id>, b: Symbol<'id>) {
        let (a, b) = (self.find(a), self.find(b));
        if a != b {
            self.parent.insert(a, b);
        }
    }
}

#[cfg(test)]
mod tests {
    use std::collections::BTreeSet;

    use proptest::prelude::*;

    use super::*;
    use crate::syntax::substitute_map;
    use crate::syntax::testing::{formula, model, qf_formula, with_fixture, Domains, Fixture};

    fn fail(e: impl fmt::Display) -> TestCaseError {
        TestCaseError::fail(e.to_string())
    }

    /// Is some node of `root` picked by `found`?
    fn any_node(ctx: &Context<'_>, root: ExprId, found: impl Fn(ExprId) -> bool) -> bool {
        let mut any = false;
        visit(ctx, root, |id| any |= found(id));
        any
    }

    fn symbols_of<'id>(ctx: &Context<'id>, fs: &[Formula<'id>]) -> BTreeSet<Symbol<'id>> {
        fs.iter().flat_map(|&f| ctx.symbols(f)).collect()
    }

    /// `e` with each fixture constant `c` replaced by `f(c)`, for a unary
    /// function symbol `f` of its type, `depth` times over.
    fn with_applications<'id>(
        fx: &mut Fixture<'id>,
        e: Expr<'id>,
        depth: usize,
    ) -> Result<Expr<'id>, TestCaseError> {
        let typed =
            |syms: &[Symbol<'id>], t: TypFo| syms.iter().map(move |&s| (s, t)).collect::<Vec<_>>();
        let constants = [
            typed(&fx.ints, TypFo::Int),
            typed(&fx.reals, TypFo::Real),
            typed(&fx.props, TypFo::Bool),
        ];
        let mut map = SymbolMap::new();
        for (c, t) in constants.into_iter().flatten() {
            let f = fx.ctx.mk_symbol("f", Typ::Fun(vec![t], t));
            let arg = fx.ctx.mk_const(c).map_err(fail)?;
            map.insert(c, fx.ctx.mk_app(f, &[arg]).map_err(fail)?);
        }
        (0..depth).try_fold(e, |e, _| substitute_map(&mut fx.ctx, &map, e).map_err(fail))
    }

    proptest! {
        /// `flatten` preserves meaning, leaves no junction directly under
        /// one of its kind, and is idempotent.
        #[test]
        fn flatten_flattens(phi in formula(), m in model()) {
            with_fixture(|fx| {
                fx.domains = Domains::Small;
                let phi = fx.formula(&phi);
                let m = fx.model(&m);
                let flat = flatten(&mut fx.ctx, phi);
                prop_assert_eq!(fx.holds(&m, flat), fx.holds(&m, phi));
                let ctx = &fx.ctx;
                let nested = any_node(ctx, flat.id, |id| match ctx.node(id) {
                    SExprNode::And(ps) => ps.iter().any(|&p| matches!(ctx.node(p), SExprNode::And(_))),
                    SExprNode::Or(ps) => ps.iter().any(|&p| matches!(ctx.node(p), SExprNode::Or(_))),
                    _ => false,
                });
                prop_assert!(!nested, "{}", ctx.display(flat));
                prop_assert_eq!(flatten(&mut fx.ctx, flat), flat);
                Ok(())
            })?;
        }

        /// `eliminate_ite` preserves meaning and leaves no `ite` term.
        #[test]
        fn eliminate_ite_eliminates(phi in formula(), m in model()) {
            with_fixture(|fx| {
                fx.domains = Domains::Small;
                let phi = fx.formula(&phi);
                let m = fx.model(&m);
                let result = eliminate_ite(&mut fx.ctx, phi);
                prop_assert_eq!(fx.holds(&m, result), fx.holds(&m, phi));
                let ctx = &fx.ctx;
                let ite = any_node(ctx, result.id, |id| {
                    matches!(ctx.node(id), SExprNode::Ite(..)) && !is_formula(ctx, id)
                });
                prop_assert!(!ite, "{}", ctx.display(result));
                prop_assert!(ctx.symbols(result).is_subset(&ctx.symbols(phi)));
                Ok(())
            })?;
        }

        /// `purify` leaves no application to arguments, and substituting its
        /// map back until no fresh constant remains gives the input.
        #[test]
        fn purify_round_trips(phi in formula(), depth in 0..3_usize) {
            with_fixture(|fx| {
                let phi = fx.formula(&phi);
                let phi = with_applications(fx, phi.into(), depth)?;
                let (pure, map) = purify(&mut fx.ctx, phi).map_err(fail)?;
                let ctx = &fx.ctx;
                let applied = any_node(ctx, pure.id(), |id| {
                    matches!(ctx.node(id), SExprNode::App(_, args) if !args.is_empty())
                });
                prop_assert!(!applied, "{}", ctx.display(pure));
                let mut back = pure;
                for _ in 0..=map.len() {
                    back = substitute_map(&mut fx.ctx, &map, back).map_err(fail)?;
                }
                prop_assert_eq!(back, phi);
                Ok(())
            })?;
        }

        /// `eliminate_floor` leaves no `floor`, and its result holds exactly
        /// when the input does, with each fresh constant at the floor of its
        /// term, and never with one of them off by one. It errors exactly
        /// when a `floor` has a free variable.
        #[test]
        fn eliminate_floor_is_equisatisfiable(
            phi in qf_formula(),
            m in model(),
            off in any::<prop::sample::Index>(),
            up in any::<bool>(),
        ) {
            with_fixture(|fx| {
                let phi = fx.formula(&phi);
                let phi = fx.at_free_values(&m, phi);
                let open = any_node(&fx.ctx, phi.id, |id| {
                    matches!(fx.ctx.node(id), SExprNode::Floor(_)) && !fx.ctx.id_vars(id).is_empty()
                });
                let (result, map) = match eliminate_floor(&mut fx.ctx, phi) {
                    Ok(r) => r,
                    Err(_) if open => return Ok(()),
                    Err(e) => return Err(fail(e)),
                };
                prop_assert!(!open);
                let ctx = &fx.ctx;
                prop_assert!(!any_node(ctx, result.id, |id| matches!(ctx.node(id), SExprNode::Floor(_))));
                // Floors of integer terms are just their arguments.
                prop_assert!(map.values().all(|&t| ctx.expr_typ(t) == TypFo::Real));
                let mut m = fx.model(&m);
                let expected = fx.holds(&m, phi);
                // The fresh constants in an order in which each term only
                // mentions earlier ones.
                let mut order: Vec<(Symbol<'_>, ArithTerm<'_>)> = Vec::new();
                while order.len() < map.len() {
                    let before = order.len();
                    for (&s, &t) in &map {
                        let ready = fx.ctx.symbols(t).iter().all(|u| {
                            !map.contains_key(u) || order.iter().any(|(v, _)| v == u)
                        });
                        if ready && !order.iter().any(|(v, _)| *v == s) {
                            order.push((s, t));
                        }
                    }
                    prop_assert!(order.len() > before, "the floor terms are not nested");
                }
                for &(s, t) in &order {
                    let v = fx.value(&m, t).floor();
                    m.set_const(s, crate::num::QQ::of_zz(&v));
                }
                prop_assert_eq!(fx.holds(&m, result), expected);
                if !order.is_empty() {
                    let &(s, t) = off.get(&order);
                    let v = fx.value(&m, t).floor();
                    let shift = if up { 1 } else { -1 };
                    m.set_const(s, crate::num::QQ::of_zz(&v) + crate::num::QQ::of_i64(shift));
                    prop_assert!(!fx.holds(&m, result));
                }
                Ok(())
            })?;
        }

        /// The groups of `partition_implicant` are nonempty, together are
        /// the literals in order, share no symbols, and are each connected;
        /// symbol-free literals are the first group.
        #[test]
        fn partition_partitions(literals in prop::collection::vec(qf_formula(), 0..8)) {
            with_fixture(|fx| {
                let literals: Vec<Formula<'_>> = literals.iter().map(|l| fx.formula(l)).collect();
                let ctx = &fx.ctx;
                let groups = partition_implicant(ctx, &literals);
                let mut all: Vec<Formula<'_>> = Vec::new();
                for (i, group) in groups.iter().enumerate() {
                    prop_assert!(!group.is_empty());
                    let ground = group.iter().all(|&f| ctx.symbols(f).is_empty());
                    prop_assert!(i == 0 || !ground, "a symbol-free group that is not first");
                    if !ground {
                        // Connected: grow a component from the first literal.
                        let mut reached = symbols_of(ctx, group.get(..1).unwrap_or_default());
                        let mut grew = true;
                        while grew {
                            let next: BTreeSet<_> = group
                                .iter()
                                .filter(|&&f| !ctx.symbols(f).is_disjoint(&reached))
                                .flat_map(|&f| ctx.symbols(f))
                                .collect();
                            grew = next.len() > reached.len();
                            reached = next;
                        }
                        prop_assert_eq!(&reached, &symbols_of(ctx, group));
                    }
                    for other in groups.iter().skip(i + 1) {
                        prop_assert!(symbols_of(ctx, group).is_disjoint(&symbols_of(ctx, other)));
                    }
                    all.extend(group);
                }
                let count = |fs: &[Formula<'_>]| {
                    let mut counts: HashMap<ExprId, usize> = HashMap::new();
                    for f in fs {
                        *counts.entry(f.id).or_default() += 1;
                    }
                    counts
                };
                prop_assert_eq!(count(&all), count(&literals));
                // Order within each group is that of the input. (Equal
                // literals share their symbols, so land in the same group.)
                for group in &groups {
                    let in_order: Vec<Formula<'_>> =
                        literals.iter().filter(|l| group.contains(l)).copied().collect();
                    prop_assert_eq!(&in_order, group);
                }
                Ok(())
            })?;
        }
    }

    /// An application, or a `floor`, of a bound variable cannot be
    /// replaced by a constant.
    #[test]
    fn bound_arguments_are_reported() -> Result<(), TestCaseError> {
        with_fixture(|fx| {
            let ctx = &mut fx.ctx;
            let f = ctx.mk_symbol("f", Typ::Fun(vec![TypFo::Real], TypFo::Real));
            let x = ctx.mk_var(0, TypFo::Real);
            let Expr::ArithTerm(fx_app) = ctx.mk_app(f, &[x]).map_err(fail)? else {
                return Err(TestCaseError::fail("an arithmetic application"));
            };
            let zero = ctx.mk_zero();
            let body = ctx.mk_leq(fx_app, zero);
            let phi = ctx.mk_exists("x", TypFo::Real, body).map_err(fail)?;
            prop_assert!(purify(ctx, phi.into()).is_err());
            let Expr::ArithTerm(x) = x else {
                return Err(TestCaseError::fail("an arithmetic variable"));
            };
            let floor = ctx.mk_floor(x);
            let body = ctx.mk_leq(floor, zero);
            let phi = ctx.mk_exists("x", TypFo::Real, body).map_err(fail)?;
            prop_assert!(eliminate_floor(ctx, phi).is_err());
            Ok(())
        })
    }
}
