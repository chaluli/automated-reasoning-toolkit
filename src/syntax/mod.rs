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
pub use pretty::ExprDisplay;
pub use substitution::{
    rewrite, substitute, substitute_const, substitute_map, RewriteError, Rewriter, SubstError,
};
pub use symbol::{Symbol, SymbolMap, SymbolSet};
pub use types::{Typ, TypArith, TypArr, TypFo, TypTerm};
pub use vars::VarTypeError;
