//! Expression handles and views: the branded handles [`ArithTerm`],
//! [`ArrTerm`] and [`Formula`] (and the sums [`Term`] and [`Expr`]), and the
//! `*View` enums that [`Context`](super::Context) destructures them into.

use crate::num::QQ;

use super::symbol::{Brand, Symbol};
use super::types::{TypArith, TypFo};

// Note: typing of nodes is done by `Context::id_typ`, which has access to the
// symbol table needed to resolve the result type of `App` nodes.

// ---------------------------------------------------------------------------
// Internal representation
// ---------------------------------------------------------------------------

/// Raw interned expression ID (index into the context arena).
///
/// Unlike the public handles, it is not branded: it is only meaningful with
/// the context that created it, and crate code must not mix ids between
/// contexts (doing so reads the wrong node or panics).
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub(crate) struct ExprId(pub(crate) u32);

/// Internal s-expression node stored in the arena.
///
/// All child references are `ExprId`s — this is the hash-consed representation.
#[derive(Clone, PartialEq, Eq, Hash, Debug)]
pub(crate) enum SExprNode<'id> {
    // --- Arithmetic ---
    Real(QQ),
    Add(Vec<ExprId>),
    Mul(Vec<ExprId>),
    Div(ExprId, ExprId),
    Mod(ExprId, ExprId),
    Floor(ExprId),
    Neg(ExprId),

    // --- Variables & applications ---
    Var(u32, TypFo),
    App(Symbol<'id>, Vec<ExprId>),

    // --- Array ---
    Select(ExprId, ExprId),
    Store(ExprId, ExprId, ExprId),

    // --- Boolean ---
    True,
    False,
    And(Vec<ExprId>),
    Or(Vec<ExprId>),
    Not(ExprId),
    Eq(ExprId, ExprId),
    Leq(ExprId, ExprId),
    Lt(ExprId, ExprId),
    ArrEq(ExprId, ExprId),
    Exists(String, TypFo, ExprId),
    Forall(String, TypFo, ExprId),

    // --- Conditional ---
    Ite(ExprId, ExprId, ExprId),
}

impl SExprNode<'_> {
    /// Is this node a quantifier (i.e., does it bind de Bruijn index 0 in its body)?
    pub(crate) fn is_binder(&self) -> bool {
        matches!(self, Self::Exists(..) | Self::Forall(..))
    }

    /// Call `f` on each child, in order.
    pub(crate) fn for_each_child(&self, mut f: impl FnMut(ExprId)) {
        match self {
            Self::Real(_) | Self::True | Self::False | Self::Var(..) => {}
            Self::Add(cs) | Self::Mul(cs) | Self::And(cs) | Self::Or(cs) | Self::App(_, cs) => {
                cs.iter().copied().for_each(f);
            }
            Self::Div(a, b)
            | Self::Mod(a, b)
            | Self::Eq(a, b)
            | Self::Leq(a, b)
            | Self::Lt(a, b)
            | Self::ArrEq(a, b)
            | Self::Select(a, b) => {
                f(*a);
                f(*b);
            }
            Self::Floor(a)
            | Self::Neg(a)
            | Self::Not(a)
            | Self::Exists(_, _, a)
            | Self::Forall(_, _, a) => f(*a),
            Self::Store(a, b, c) | Self::Ite(a, b, c) => {
                f(*a);
                f(*b);
                f(*c);
            }
        }
    }

    /// Rebuild this node with each child replaced by `f(child)`, in order.
    pub(crate) fn map_children(self, mut f: impl FnMut(ExprId) -> ExprId) -> Self {
        match self {
            Self::Real(_) | Self::True | Self::False | Self::Var(..) => self,
            Self::Add(cs) => Self::Add(cs.into_iter().map(&mut f).collect()),
            Self::Mul(cs) => Self::Mul(cs.into_iter().map(&mut f).collect()),
            Self::And(cs) => Self::And(cs.into_iter().map(&mut f).collect()),
            Self::Or(cs) => Self::Or(cs.into_iter().map(&mut f).collect()),
            Self::App(sym, cs) => Self::App(sym, cs.into_iter().map(&mut f).collect()),
            Self::Div(a, b) => Self::Div(f(a), f(b)),
            Self::Mod(a, b) => Self::Mod(f(a), f(b)),
            Self::Eq(a, b) => Self::Eq(f(a), f(b)),
            Self::Leq(a, b) => Self::Leq(f(a), f(b)),
            Self::Lt(a, b) => Self::Lt(f(a), f(b)),
            Self::ArrEq(a, b) => Self::ArrEq(f(a), f(b)),
            Self::Select(a, b) => Self::Select(f(a), f(b)),
            Self::Floor(a) => Self::Floor(f(a)),
            Self::Neg(a) => Self::Neg(f(a)),
            Self::Not(a) => Self::Not(f(a)),
            Self::Exists(name, typ, body) => Self::Exists(name, typ, f(body)),
            Self::Forall(name, typ, body) => Self::Forall(name, typ, f(body)),
            Self::Store(a, b, c) => Self::Store(f(a), f(b), f(c)),
            Self::Ite(a, b, c) => Self::Ite(f(a), f(b), f(c)),
        }
    }
}

// ---------------------------------------------------------------------------
// Public typed handles
// ---------------------------------------------------------------------------

/// An arithmetic term (integer or real sort).
///
/// Like every handle, it is branded with the lifetime `'id` of the
/// [`Context`](super::Context) that created it and can only be used with
/// that context.
#[derive(Clone, Copy, PartialEq, Eq, Hash)]
pub struct ArithTerm<'id> {
    pub(crate) id: ExprId,
    pub(crate) _phantom: Brand<'id>,
}

/// An array term.
#[derive(Clone, Copy, PartialEq, Eq, Hash)]
pub struct ArrTerm<'id> {
    pub(crate) id: ExprId,
    pub(crate) _phantom: Brand<'id>,
}

/// A boolean formula.
#[derive(Clone, Copy, PartialEq, Eq, Hash)]
pub struct Formula<'id> {
    pub(crate) id: ExprId,
    pub(crate) _phantom: Brand<'id>,
}

/// A generic term (either arithmetic or array).
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub enum Term<'id> {
    /// An arithmetic term.
    Arith(ArithTerm<'id>),
    /// An array term.
    Arr(ArrTerm<'id>),
}

/// Any expression (term or formula).
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub enum Expr<'id> {
    /// An arithmetic term.
    ArithTerm(ArithTerm<'id>),
    /// An array term.
    ArrTerm(ArrTerm<'id>),
    /// A formula.
    Formula(Formula<'id>),
}

impl<'id> From<ArithTerm<'id>> for Expr<'id> {
    fn from(t: ArithTerm<'id>) -> Self {
        Self::ArithTerm(t)
    }
}

impl<'id> From<ArrTerm<'id>> for Expr<'id> {
    fn from(t: ArrTerm<'id>) -> Self {
        Self::ArrTerm(t)
    }
}

impl ArithTerm<'_> {
    /// This term's index in its context, which is the same for every handle
    /// to the same term: see [`Context::arith_term_by_index`](super::Context::arith_term_by_index).
    #[must_use]
    pub fn index(self) -> u32 {
        self.id.0
    }
}

impl<'id> From<Formula<'id>> for Expr<'id> {
    fn from(f: Formula<'id>) -> Self {
        Self::Formula(f)
    }
}

impl<'id> From<Term<'id>> for Expr<'id> {
    fn from(t: Term<'id>) -> Self {
        match t {
            Term::Arith(a) => Self::ArithTerm(a),
            Term::Arr(a) => Self::ArrTerm(a),
        }
    }
}

impl<'id> From<ArithTerm<'id>> for Term<'id> {
    fn from(t: ArithTerm<'id>) -> Self {
        Self::Arith(t)
    }
}

impl<'id> From<ArrTerm<'id>> for Term<'id> {
    fn from(t: ArrTerm<'id>) -> Self {
        Self::Arr(t)
    }
}

// --- Debug impls ---

impl<'id> std::fmt::Debug for ArithTerm<'id> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "ArithTerm(#{})", self.id.0)
    }
}

impl<'id> std::fmt::Debug for ArrTerm<'id> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "ArrTerm(#{})", self.id.0)
    }
}

impl<'id> std::fmt::Debug for Formula<'id> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "Formula(#{})", self.id.0)
    }
}

// --- Expr utility methods ---

impl<'id> Expr<'id> {
    /// Get the raw `ExprId` for this expression.
    pub(crate) fn id(self) -> ExprId {
        match self {
            Self::ArithTerm(t) => t.id,
            Self::ArrTerm(t) => t.id,
            Self::Formula(f) => f.id,
        }
    }
}

// ---------------------------------------------------------------------------
// View types — destructured representations for pattern matching
// ---------------------------------------------------------------------------

/// Quantifier kind.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Quantifier {
    /// Existential: `exists x. p`.
    Exists,
    /// Universal: `forall x. p`.
    Forall,
}

impl Quantifier {
    /// The other quantifier: `!(exists x. p)` is `forall x. !p`, and vice
    /// versa.
    #[must_use]
    pub fn dual(self) -> Self {
        match self {
            Self::Exists => Self::Forall,
            Self::Forall => Self::Exists,
        }
    }
}

/// Arithmetic comparison kind.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum ArithCmp {
    /// `a = b`.
    Eq,
    /// `a <= b`.
    Leq,
    /// `a < b`.
    Lt,
}

/// An atomic formula.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Atom<'id> {
    /// The comparison `a op b` of two arithmetic terms.
    Arith(ArithCmp, ArithTerm<'id>, ArithTerm<'id>),
    /// The equality `a = b` of two arrays.
    ArrEq(ArrTerm<'id>, ArrTerm<'id>),
}

/// A proposition (boolean variable or boolean-valued application).
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Proposition<'id> {
    /// A `Bool` de Bruijn variable.
    Var(u32),
    /// The application of a `Bool`-valued symbol to its arguments (none for
    /// a constant).
    App(Symbol<'id>, Vec<Expr<'id>>),
}

/// Destructured view of an arithmetic term.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ArithTermView<'id> {
    /// A rational literal (`Int` if it is an integer).
    Real(QQ),
    /// The application of an arithmetic-valued symbol to its arguments (none
    /// for a constant).
    App(Symbol<'id>, Vec<Expr<'id>>),
    /// A de Bruijn variable and its type.
    Var(u32, TypArith),
    /// `a + b + ...`.
    Add(Vec<ArithTerm<'id>>),
    /// `a * b * ...`.
    Mul(Vec<ArithTerm<'id>>),
    /// Real division `a / b`.
    Div(ArithTerm<'id>, ArithTerm<'id>),
    /// Euclidean remainder `a mod b` (SMT-LIB's `mod`) of `Int` terms.
    Mod(ArithTerm<'id>, ArithTerm<'id>),
    /// `floor(a)`, the greatest integer at most `a`.
    Floor(ArithTerm<'id>),
    /// `-a`.
    Neg(ArithTerm<'id>),
    /// `if c then a else b`.
    Ite(Formula<'id>, ArithTerm<'id>, ArithTerm<'id>),
    /// The array read `a[i]`.
    Select(ArrTerm<'id>, ArithTerm<'id>),
}

/// Destructured view of an array term.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ArrTermView<'id> {
    /// The application of an array-valued symbol to its arguments (none for
    /// a constant).
    App(Symbol<'id>, Vec<Expr<'id>>),
    /// An `Arr` de Bruijn variable.
    Var(u32),
    /// The array update `a[i := v]`.
    Store(ArrTerm<'id>, ArithTerm<'id>, ArithTerm<'id>),
    /// `if c then a else b`.
    Ite(Formula<'id>, ArrTerm<'id>, ArrTerm<'id>),
}

/// Destructured view of a formula.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum FormulaView<'id> {
    /// `true`.
    True,
    /// `false`.
    False,
    /// `p && q && ...`.
    And(Vec<Formula<'id>>),
    /// `p || q || ...`.
    Or(Vec<Formula<'id>>),
    /// `!p`.
    Not(Formula<'id>),
    /// A quantifier, the bound variable's name (for printing) and type, and
    /// the body, in which de Bruijn variable 0 is the bound variable.
    Quantify(Quantifier, String, TypFo, Formula<'id>),
    /// An atomic comparison.
    Atom(Atom<'id>),
    /// A Boolean variable or application.
    Proposition(Proposition<'id>),
    /// `if c then p else q`.
    Ite(Formula<'id>, Formula<'id>, Formula<'id>),
}
