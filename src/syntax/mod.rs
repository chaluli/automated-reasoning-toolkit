//! Terms and formulas.
//!
//! Expressions are built by, and live in, a [`Context`]: it hash-conses them
//! (building an expression that exists returns the same handle, so equality
//! of handles is syntactic equality), records their sorts, and owns the
//! [`Symbol`]s they mention. The handles [`ArithTerm`], [`ArrTerm`] and
//! [`Formula`] (and [`Expr`] and [`Term`], which hold any of them) are
//! `Copy` and are branded with their context's lifetime, so they cannot be
//! used with another context; [`Context::scope`] makes a context for the
//! duration of a closure.
//!
//! - **Sorts** ([`Typ`], [`TypFo`], ...): `Int`, `Real` (with `Int` a
//!   subtype), `Bool`, integer-indexed arrays, and function types for
//!   uninterpreted functions.
//! - **Construction**: the `mk_*` methods of [`Context`]. Quantifiers bind
//!   de Bruijn variables ([`Context::mk_var`]), and symbols of base type are
//!   constants ([`Context::mk_const`]).
//! - **Inspection**: [`Context::view_formula`] and
//!   [`Context::view_arith_term`] show one layer of an expression
//!   ([`FormulaView`], [`ArithTermView`]), and [`Context::display`] prints
//!   it.
//! - **Substitution and rewriting**: [`substitute`] (of variables),
//!   [`substitute_map`] and [`substitute_const`] (of constants), and
//!   [`rewrite`] (bottom-up or top-down, by a [`Rewriter`]).
//! - **Transformations**: normal forms, miniscoping and simplification in
//!   [`transform`].
//!
//! ```
//! use automated_reasoning_toolkit::syntax::{ArithTermView, Context, Expr, Typ};
//!
//! Context::scope(|mut ctx| {
//!     let n = ctx.mk_symbol("n", Typ::Int);
//!     let Ok(Expr::ArithTerm(n)) = ctx.mk_const(n) else { unreachable!() };
//!     let one = ctx.mk_int(1);
//!     let a = ctx.mk_add(&[n, one]);
//!     let b = ctx.mk_add(&[n, one]);
//!     assert_eq!(a, b); // hash-consed
//!     assert!(matches!(ctx.view_arith_term(a), ArithTermView::Add(ts) if ts == [n, one]));
//! });
//! ```

mod context;
mod env;
mod expr;
mod pretty;
mod substitution;
mod symbol;
#[cfg(test)]
pub(crate) mod testing;
pub mod transform;
pub(crate) mod traverse;
mod types;
mod vars;

pub use context::{AppError, Context, IntArgError, IntOp, NameAlreadyRegistered};
pub use env::Env;
pub use expr::{
    ArithCmp, ArithTerm, ArithTermView, ArrTerm, ArrTermView, Atom, Expr, Formula, FormulaView,
    Proposition, Quantifier, Term,
};
pub(crate) use expr::{ExprId, SExprNode};
pub use pretty::ExprDisplay;
pub(crate) use substitution::shift_vars;
pub use substitution::{
    rewrite, substitute, substitute_const, substitute_map, IndexOverflow, RewriteError, Rewriter,
    SubstError,
};
pub use symbol::{Symbol, SymbolMap, SymbolSet};
pub use types::{is_subtype, Typ, TypArith, TypArr, TypFo, TypTerm};
pub use vars::VarTypeError;
