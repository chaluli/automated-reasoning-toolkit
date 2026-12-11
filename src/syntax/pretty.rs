//! Context-aware pretty-printing for syntax handles.
//!
//! Typed handles (`ArithTerm`, `ArrTerm`, `Formula`, `Term`, `Expr`) cannot
//! implement `Display` directly because they don't carry their `Context`.
//! Instead, [`Context::display`] returns an [`ExprDisplay`] adapter that
//! borrows the context and implements `Display`.
//!
//! ```
//! use automated_reasoning_toolkit::syntax::{Context, Expr, Typ, TypFo};
//!
//! let s = Context::scope(|mut ctx| {
//!     let x = ctx.mk_symbol("x", Typ::Int);
//!     let Ok(Expr::ArithTerm(x)) = ctx.mk_const(x) else { unreachable!() };
//!     let v = ctx.mk_var(0, TypFo::Int);
//!     let Expr::ArithTerm(v) = v else { unreachable!() };
//!     let le = ctx.mk_leq(x, v);
//!     let phi = ctx.mk_forall("y", TypFo::Int, le).unwrap();
//!     ctx.display(phi).to_string()
//! });
//! assert!(s.contains("forall y : int."));
//! ```
//!
//! Output uses ASCII infix notation:
//!   - boolean: `&&`, `||`, `!`, `=>`, `<=>`, quantifiers `forall x : t. ...`
//!   - arithmetic: `+`, `*`, `-`, `/`, `mod`, `floor(...)`
//!   - relations: `=`, `<`, `<=`
//!   - arrays: `a[i]`, `a[i := v]`
//!   - if-then-else: `(if c then t else e)`
//!
//! Bound de Bruijn variables are printed using the binder's name; free
//! variables print as `#<index>`, where the index is relative to the whole
//! printed expression (the index reported by `Context::free_vars`).

use std::fmt;

use super::context::Context;
use super::expr::{
    ArithCmp, ArithTerm, ArithTermView, ArrTerm, ArrTermView, Atom, Expr, Formula, FormulaView,
    Proposition, Quantifier,
};

/// `Display` adapter produced by [`Context::display`].
#[derive(Debug)]
pub struct ExprDisplay<'a, 'id> {
    ctx: &'a Context<'id>,
    expr: Expr<'id>,
}

impl<'id> Context<'id> {
    /// Return a `Display` adapter that pretty-prints `e` against this context.
    ///
    /// Accepts any handle convertible to `Expr<'id>` (`ArithTerm`, `ArrTerm`,
    /// `Formula`, `Term`, or `Expr` itself).
    ///
    /// The output is for people to read, not a serialisation: bound
    /// variables print as their binder's name without renaming to avoid
    /// shadowing, and symbol names need not be unique, so different
    /// expressions can print the same way.
    pub fn display<E: Into<Expr<'id>>>(&self, e: E) -> ExprDisplay<'_, 'id> {
        ExprDisplay {
            ctx: self,
            expr: e.into(),
        }
    }
}

impl<'id> fmt::Display for ExprDisplay<'_, 'id> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        // An explicit work stack instead of recursion, so that deep
        // expressions cannot overflow the call stack. Items are processed in
        // order; `Bind`/`Unbind` track the names of enclosing binders.
        let mut env: Vec<String> = Vec::new();
        let mut stack = vec![Item::Expr(self.expr)];
        while let Some(item) = stack.pop() {
            match item {
                Item::Text(text) => f.write_str(&text)?,
                Item::Bind(name) => env.push(name),
                Item::Unbind => {
                    env.pop();
                }
                Item::Expr(e) => {
                    let items = expand(self.ctx, &env, e);
                    stack.extend(items.into_iter().rev());
                }
            }
        }
        Ok(())
    }
}

/// A unit of pending output.
enum Item<'id> {
    Text(String),
    Expr(Expr<'id>),
    /// Enter the scope of a binder with this name.
    Bind(String),
    /// Leave the innermost binder's scope.
    Unbind,
}

fn text<'id>(s: impl Into<String>) -> Item<'id> {
    Item::Text(s.into())
}

/// The output for `e`, one level deep: text, with subexpressions left as
/// [`Item::Expr`] to be expanded in turn.
fn expand<'id>(ctx: &Context<'id>, env: &[String], e: Expr<'id>) -> Vec<Item<'id>> {
    match e {
        Expr::ArithTerm(t) => expand_arith(ctx, env, t),
        Expr::ArrTerm(t) => expand_arr(ctx, env, t),
        Expr::Formula(p) => expand_formula(ctx, env, p),
    }
}

fn expand_arith<'id>(ctx: &Context<'id>, env: &[String], t: ArithTerm<'id>) -> Vec<Item<'id>> {
    match ctx.view_arith_term(t) {
        ArithTermView::Real(q) => vec![text(q.to_string())],
        ArithTermView::App(sym, args) => app(ctx.show_symbol(sym), &args),
        ArithTermView::Var(i, _) => vec![var(env, i)],
        ArithTermView::Add(cs) => nary(&cs, " + "),
        ArithTermView::Mul(cs) => nary(&cs, " * "),
        ArithTermView::Div(a, b) => binop(a, " / ", b),
        ArithTermView::Mod(a, b) => binop(a, " mod ", b),
        ArithTermView::Floor(a) => vec![text("floor("), a.into_item(), text(")")],
        ArithTermView::Neg(a) => vec![text("-"), a.into_item()],
        ArithTermView::Ite(c, then_, else_) => ite(c, then_, else_),
        ArithTermView::Select(arr, idx) => {
            vec![arr.into_item(), text("["), idx.into_item(), text("]")]
        }
    }
}

fn expand_arr<'id>(ctx: &Context<'id>, env: &[String], t: ArrTerm<'id>) -> Vec<Item<'id>> {
    match ctx.view_arr_term(t) {
        ArrTermView::App(sym, args) => app(ctx.show_symbol(sym), &args),
        ArrTermView::Var(i) => vec![var(env, i)],
        ArrTermView::Store(arr, idx, val) => vec![
            arr.into_item(),
            text("["),
            idx.into_item(),
            text(" := "),
            val.into_item(),
            text("]"),
        ],
        ArrTermView::Ite(c, then_, else_) => ite(c, then_, else_),
    }
}

fn expand_formula<'id>(ctx: &Context<'id>, env: &[String], p: Formula<'id>) -> Vec<Item<'id>> {
    match ctx.view_formula(p) {
        FormulaView::True => vec![text("true")],
        FormulaView::False => vec![text("false")],
        FormulaView::And(cs) if cs.is_empty() => vec![text("true")],
        FormulaView::Or(cs) if cs.is_empty() => vec![text("false")],
        FormulaView::And(cs) => nary(&cs, " && "),
        FormulaView::Or(cs) => nary(&cs, " || "),
        FormulaView::Not(q) => vec![text("!"), q.into_item()],
        FormulaView::Quantify(q, name, typ, body) => {
            let kw = match q {
                Quantifier::Forall => "forall",
                Quantifier::Exists => "exists",
            };
            vec![
                text(format!("({kw} {name} : {typ}. ")),
                Item::Bind(name),
                body.into_item(),
                Item::Unbind,
                text(")"),
            ]
        }
        FormulaView::Atom(Atom::Arith(cmp, a, b)) => {
            let op = match cmp {
                ArithCmp::Eq => " = ",
                ArithCmp::Leq => " <= ",
                ArithCmp::Lt => " < ",
            };
            binop(a, op, b)
        }
        FormulaView::Atom(Atom::ArrEq(a, b)) => binop(a, " = ", b),
        FormulaView::Proposition(Proposition::Var(i)) => vec![var(env, i)],
        FormulaView::Proposition(Proposition::App(sym, args)) => app(ctx.show_symbol(sym), &args),
        FormulaView::Ite(c, then_, else_) => ite(c, then_, else_),
    }
}

/// Conversion of a handle into a pending subexpression.
trait IntoItem<'id> {
    fn into_item(self) -> Item<'id>;
}

impl<'id, E: Into<Expr<'id>>> IntoItem<'id> for E {
    fn into_item(self) -> Item<'id> {
        Item::Expr(self.into())
    }
}

fn var<'id>(env: &[String], i: u32) -> Item<'id> {
    let idx = i as usize;
    match env.len().checked_sub(idx + 1).and_then(|j| env.get(j)) {
        Some(name) => text(name.clone()),
        // Free: print the index relative to the whole expression, so a free
        // variable prints the same way at every binder depth.
        None => text(format!("#{}", idx - env.len())),
    }
}

fn app<'id>(name: &str, args: &[Expr<'id>]) -> Vec<Item<'id>> {
    if args.is_empty() {
        return vec![text(name)];
    }
    let mut items = vec![text(format!("{name}("))];
    for (i, arg) in args.iter().enumerate() {
        if i > 0 {
            items.push(text(", "));
        }
        items.push(Item::Expr(*arg));
    }
    items.push(text(")"));
    items
}

fn binop<'id>(a: impl IntoItem<'id>, op: &str, b: impl IntoItem<'id>) -> Vec<Item<'id>> {
    vec![text("("), a.into_item(), text(op), b.into_item(), text(")")]
}

fn nary<'id, E: Copy + IntoItem<'id>>(terms: &[E], sep: &str) -> Vec<Item<'id>> {
    let mut items = vec![text("(")];
    for (i, t) in terms.iter().enumerate() {
        if i > 0 {
            items.push(text(sep));
        }
        items.push(t.into_item());
    }
    items.push(text(")"));
    items
}

fn ite<'id>(
    c: Formula<'id>,
    then_: impl IntoItem<'id>,
    else_: impl IntoItem<'id>,
) -> Vec<Item<'id>> {
    vec![
        text("(if "),
        c.into_item(),
        text(" then "),
        then_.into_item(),
        text(" else "),
        else_.into_item(),
        text(")"),
    ]
}

#[cfg(test)]
mod properties {
    //! The printed form is not fully specified (e.g. parenthesisation), so
    //! only the guarantees in the module documentation are tested. A
    //! print/parse round trip is the natural specification once a parser
    //! exists.

    use std::collections::BTreeSet;

    use proptest::prelude::*;

    use crate::syntax::testing::{formula, with_fixture};

    /// The indices `i` of all `#i` tokens in `s`.
    fn hash_vars(s: &str) -> BTreeSet<u32> {
        s.split('#')
            .skip(1)
            .filter_map(|rest| {
                let digits: String = rest.chars().take_while(char::is_ascii_digit).collect();
                digits.parse().ok()
            })
            .collect()
    }

    proptest! {
        /// Free variables print as `#i`, and nothing else does.
        #[test]
        fn free_variables_print_as_hash_index(phi in formula()) {
            with_fixture(|fx| {
                let phi = fx.formula(&phi);
                let printed = fx.ctx.display(phi).to_string();
                let free: BTreeSet<u32> = fx.ctx.free_vars(phi)?.into_keys().collect();
                prop_assert_eq!(hash_vars(&printed), free);
                Ok(())
            })?;
        }

        /// Bound variables print as their binder's name: a closed formula
        /// prints no `#i` tokens.
        #[test]
        fn bound_variables_print_by_name(phi in formula()) {
            with_fixture(|fx| {
                let mut closed = fx.formula(&phi);
                // Each binder binds index 0; give it the type of the lowest
                // free index, so that variable is eventually bound at its own
                // type.
                while let Some((_, typ)) = fx.ctx.free_vars(closed)?.into_iter().next() {
                    closed = fx.ctx.mk_exists("x", typ, closed)?;
                }
                prop_assert!(hash_vars(&fx.ctx.display(closed).to_string()).is_empty());
                Ok(())
            })?;
        }

        /// Symbols print by name: a symbol's name appears exactly when the
        /// symbol occurs. (Fixture names do not occur in any keyword.)
        #[test]
        fn symbols_print_by_name(phi in formula()) {
            with_fixture(|fx| {
                let phi = fx.formula(&phi);
                let printed = fx.ctx.display(phi).to_string();
                let syms = fx.ctx.symbols(phi);
                for s in fx.ints.iter().chain(&fx.reals).chain(&fx.props) {
                    prop_assert_eq!(printed.contains(fx.ctx.show_symbol(*s)), syms.contains(s));
                }
                Ok(())
            })?;
        }
    }
}
