//! The primitive operations an SMT solver provides to [`super::SmtSolver`].

use std::fmt::Debug;
use std::hash::Hash;

use super::{Error, SatResult};
use crate::num::QQ;
use crate::syntax::{Quantifier, TypFo};

/// An operator of the solver's term language.
///
/// The encoder uses the operators up to [`Op::Store`], always with operands
/// of the sorts SMT-LIB requires (it inserts [`Op::ToReal`] where an `Int`
/// is used as a `Real`), and only with the arities listed. The rest appear
/// only in [`View`]s of values a backend reads back from a model.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Op {
    /// Two or more Booleans.
    And,
    /// Two or more Booleans.
    Or,
    /// One Boolean.
    Not,
    /// A Boolean condition and two operands of the same sort.
    Ite,
    /// Two operands of the same sort.
    Eq,
    /// `<=`, of two `Int`s or two `Real`s; likewise for [`Op::Lt`],
    /// [`Op::Add`], [`Op::Mul`] (two or more) and [`Op::Neg`] (one).
    Leq,
    /// Strict `<`.
    Lt,
    /// Addition.
    Add,
    /// Multiplication.
    Mul,
    /// Negation (unary minus).
    Neg,
    /// Two `Real`s.
    Div,
    /// SMT-LIB's (Euclidean) `mod`, of two `Int`s.
    Mod,
    /// The greatest integer below a `Real` (SMT-LIB's `to_int`).
    Floor,
    /// An `Int` as a `Real`.
    ToReal,
    /// An array (`Int` to `Int`) and an `Int` index.
    Select,
    /// An array, an `Int` index and an `Int` value.
    Store,
    /// Model values only: `=>`, of two Booleans.
    Implies,
    /// Model values only: subtraction, of two or more operands.
    Sub,
    /// Model values only: `>=`.
    Geq,
    /// Model values only: `>`.
    Gt,
    /// Model values only: SMT-LIB's (Euclidean) `div`, of two `Int`s.
    IDiv,
}

/// The top of a term, as read back from a model.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum View<T> {
    /// An `Int` or `Real` literal.
    Numeral(QQ),
    /// A Boolean literal.
    Bool(bool),
    /// An operator applied to operands.
    App(Op, Vec<T>),
}

/// The value of an array in a model: a default element and a list of
/// `(index, element)` exceptions, all literals. A later exception overrides
/// an earlier one at the same index.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ArrayView<T> {
    /// The element at every index not among the exceptions.
    pub default: T,
    /// The `(index, element)` exceptions, in the order they apply.
    pub stores: Vec<(T, T)>,
}

/// The primitive operations of an SMT solver.
///
/// Implement this to add a solver; [`super::SmtSolver`] then turns it into a
/// [`super::Solver`]. A backend is one incremental solver together with
/// whatever term store it needs.
///
/// # Errors
///
/// Every fallible method reports solver failures as [`Error::Backend`],
/// and terms or values it cannot handle as [`Error::Unsupported`]. The
/// `# Errors` sections below list only what each method adds to this.
pub trait Backend {
    /// A term or formula. Equality must be structural enough that the
    /// parameters given to [`Backend::function_value`] are recognised in the
    /// body it returns.
    type Term: Clone + Eq + Hash + Debug;
    /// A sort.
    type Sort: Clone + Debug;
    /// A declared constant or function symbol.
    type Fun: Clone + Debug;

    /// The sort of `typ`. Arrays are arrays from `Int` to `Int`.
    fn sort(&mut self, typ: TypFo) -> Self::Sort;

    /// Declare a new uninterpreted constant (no parameters) or function.
    /// `name` is unique among the names given to this backend.
    ///
    /// # Errors
    ///
    /// An implementation returns [`Error::Backend`] if the solver rejects
    /// the declaration.
    fn declare(
        &mut self,
        name: &str,
        params: &[Self::Sort],
        result: &Self::Sort,
    ) -> Result<Self::Fun, Error>;

    /// Apply a declared symbol to arguments of its parameter sorts (none for
    /// a constant).
    ///
    /// # Errors
    ///
    /// An implementation returns [`Error::Backend`] if the solver rejects
    /// the application (wrong arity or sorts, which the caller avoids).
    fn apply(&mut self, fun: &Self::Fun, args: &[Self::Term]) -> Result<Self::Term, Error>;

    /// A variable to be bound by [`Backend::quantify`]. The same name and
    /// sort may be requested more than once, and the result used by
    /// several quantifiers, but never by two nested ones.
    ///
    /// # Errors
    ///
    /// An implementation returns [`Error::Backend`] if the solver fails to
    /// make the variable.
    fn bound_var(&mut self, name: &str, sort: &Self::Sort) -> Result<Self::Term, Error>;

    /// The Boolean literal `value`.
    //
    /// # Errors
    ///
    /// An implementation returns [`Error::Backend`] if the solver fails to
    /// make the literal.
    fn boolean(&mut self, value: bool) -> Result<Self::Term, Error>;

    /// A literal of sort `Int` (if `int`, in which case `value` is integral)
    /// or `Real`.
    ///
    /// # Errors
    ///
    /// An implementation returns [`Error::Backend`] if the solver cannot
    /// make the literal.
    fn numeral(&mut self, value: &QQ, int: bool) -> Result<Self::Term, Error>;

    /// Apply an operator; see [`Op`] for the operands.
    ///
    /// # Errors
    ///
    /// An implementation returns [`Error::Backend`] if the operands do not
    /// fit the operator (which the encoder avoids).
    fn op(&mut self, op: Op, args: &[Self::Term]) -> Result<Self::Term, Error>;

    /// Bind `var` (from [`Backend::bound_var`]) in `body`.
    ///
    /// # Errors
    ///
    /// An implementation returns [`Error::Backend`] if the solver rejects
    /// the binder (for instance, if `body` is not Boolean).
    fn quantify(
        &mut self,
        quantifier: Quantifier,
        var: &Self::Term,
        body: &Self::Term,
    ) -> Result<Self::Term, Error>;

    /// Assert the Boolean term `formula` in the current scope.
    //
    /// # Errors
    ///
    /// An implementation returns [`Error::Backend`] if the solver rejects
    /// the assertion (for instance, a term that is not Boolean).
    fn assert(&mut self, formula: &Self::Term) -> Result<(), Error>;

    /// Open a scope of assertions.
    //
    /// # Errors
    ///
    /// An implementation returns [`Error::Backend`] if the solver fails.
    fn push(&mut self) -> Result<(), Error>;

    /// Close the `n` innermost scopes, retracting their assertions. The
    /// caller never pops more scopes than are open.
    //
    /// # Errors
    ///
    /// An implementation returns [`Error::Backend`] if the solver fails.
    fn pop(&mut self, n: u32) -> Result<(), Error>;

    /// Retract every assertion and close every scope. Declarations and
    /// terms stay valid.
    //
    /// # Errors
    ///
    /// An implementation returns [`Error::Backend`] if the solver fails.
    fn reset(&mut self) -> Result<(), Error>;

    /// Decide the assertions together with `assumptions`, which are Boolean
    /// constants (from [`Backend::declare`] and [`Backend::apply`]).
    ///
    /// # Errors
    ///
    /// An implementation returns [`Error::Backend`] if the solver fails;
    /// a solver that gives up (out of time, say) answers
    /// [`SatResult::Unknown`] instead.
    fn check(&mut self, assumptions: &[Self::Term]) -> Result<SatResult, Error>;

    /// After an `Unsat` check: a subset of its assumptions that is
    /// unsatisfiable together with the assertions.
    ///
    /// # Errors
    ///
    /// An implementation returns [`Error::Backend`] if the solver has no
    /// core (for instance, if the last check did not answer `Unsat`).
    fn unsat_core(&mut self) -> Result<Vec<Self::Term>, Error>;

    /// After an `Unknown` check: why the solver gave up, if it says.
    fn reason_unknown(&mut self) -> Option<String>;

    /// Limit each check to about `millis` milliseconds (after which it
    /// answers `Unknown`), or remove the limit.
    ///
    /// # Errors
    ///
    /// An implementation returns [`Error::Backend`] if the solver rejects
    /// the limit.
    fn set_timeout(&mut self, millis: Option<u32>) -> Result<(), Error>;

    /// After a `Sat` check: the value of a declared constant, as a literal.
    /// Constants the model leaves unconstrained get some value.
    ///
    /// # Errors
    ///
    /// An implementation returns [`Error::NoModel`] or [`Error::Backend`]
    /// if there is no model (the last check did not answer `Sat`).
    fn constant_value(&mut self, constant: &Self::Fun) -> Result<Self::Term, Error>;

    /// After a `Sat` check: the value of a declared array constant.
    ///
    /// # Errors
    ///
    /// An implementation returns [`Error::Unsupported`] for an array whose
    /// value is not a finite set of exceptions to a default (Z3's lambdas,
    /// say), and [`Error::NoModel`] or [`Error::Backend`] if there is no
    /// model.
    fn array_value(&mut self, constant: &Self::Fun) -> Result<ArrayView<Self::Term>, Error>;

    /// After a `Sat` check: the value of a declared function, as a body in
    /// terms of `params` (one term per parameter, of the parameter's sort,
    /// not otherwise used), or `None` if the model leaves it unconstrained.
    ///
    /// # Errors
    ///
    /// An implementation returns [`Error::NoModel`] or [`Error::Backend`]
    /// if there is no model, and [`Error::Unsupported`] for a value it
    /// cannot express as a body.
    fn function_value(
        &mut self,
        fun: &Self::Fun,
        params: &[Self::Term],
    ) -> Result<Option<Self::Term>, Error>;

    /// The top of a term in a model value.
    ///
    /// # Errors
    ///
    /// An implementation returns [`Error::Unsupported`] for terms other
    /// than parameters and the forms of [`View`].
    fn view(&mut self, term: &Self::Term) -> Result<View<Self::Term>, Error>;
}
