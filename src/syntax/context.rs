//! The [`Context`] that owns all symbols and hash-consed expressions:
//! constructors (`mk_*`), views (`view_*`), and queries on types, symbols
//! and free variables, with the errors the checked constructors report.

use std::marker::PhantomData;

use std::collections::BTreeMap;

use hashbrown::HashMap;

use crate::num::{Rounding, QQ};

use super::expr::{
    ArithCmp, ArithTerm, ArithTermView, ArrTerm, ArrTermView, Atom, Expr, ExprId, Formula,
    FormulaView, Proposition, Quantifier, SExprNode, Term,
};
use super::symbol::{Brand, Symbol, SymbolSet};
use super::traverse;
use super::types::{is_subtype, Typ, TypArith, TypFo, TypTerm};
use super::vars::{VarTable, VarTyp, VarTypeError, Vars};

/// A context manages symbols and expression sharing.
///
/// Every handle a context creates ([`Symbol`], [`Expr`], [`ArithTerm`],
/// [`Formula`], ...) is branded with the context's lifetime `'id`, and every
/// context has a distinct `'id`. Using a handle with a context other than
/// the one that created it is therefore a compile-time error.
///
/// Contexts are created with [`Context::scope`]:
///
/// ```
/// use automated_reasoning_toolkit::syntax::{Context, Typ};
///
/// let size = Context::scope(|mut ctx| {
///     let x = ctx.mk_symbol("x", Typ::Int);
///     let x = ctx.mk_const(x).unwrap();
///     ctx.size(x)
/// });
/// assert_eq!(size, 1);
/// ```
///
/// Handles cannot leave the closure:
///
/// ```compile_fail
/// use automated_reasoning_toolkit::syntax::Context;
///
/// let t = Context::scope(|mut ctx| ctx.mk_true()); // error: `t` escapes
/// ```
///
/// and handles from two contexts cannot be mixed:
///
/// ```compile_fail
/// use automated_reasoning_toolkit::syntax::{Context, Typ};
///
/// Context::scope(|mut a| {
///     Context::scope(|mut b| {
///         let x = a.mk_symbol("x", Typ::Int);
///         let _ = b.mk_const(x); // error: `x` belongs to `a`, not `b`
///     });
/// });
/// ```
///
/// A context holds at most `2^32` distinct expression nodes and `2^32`
/// symbols, capacity limits like those of a `Vec`: constructors panic
/// beyond them.
///
/// Constructors hash-cons: building a node that already exists returns the
/// existing handle. A new node also caches its type and its free de Bruijn
/// variables, which costs time linear in the number of its children plus
/// the total number of free variables of its children, up to a log factor
/// (nothing extra for closed children).
#[derive(Debug)]
pub struct Context<'id> {
    /// Arena of interned expression nodes, each with its cached type and
    /// free variables.
    arena: Vec<Entry<'id>>,
    /// Hash-consed free-variable lists referred to by `arena` entries.
    var_table: VarTable,
    /// Hash-consing map: node -> existing `ExprId`.
    intern_map: HashMap<SExprNode<'id>, ExprId>,
    /// Symbol table: `symbol index -> (name, type)`.
    symbols: Vec<(String, Typ)>,
    /// Named symbol registry: `name -> symbol`.
    named_symbols: HashMap<String, Symbol<'id>>,
    _brand: Brand<'id>,
}

/// An interned node with its cached type and free variables.
#[derive(Debug)]
struct Entry<'id> {
    node: SExprNode<'id>,
    typ: TypFo,
    vars: Vars,
}

impl Context<'_> {
    /// Run `f` with a new, empty context.
    ///
    /// The context and every handle it creates are branded with a lifetime
    /// `'id` that is unique to this call, so none of them can be returned
    /// from `f` or used with another context.
    pub fn scope<R>(f: impl for<'id> FnOnce(Context<'id>) -> R) -> R {
        f(Context {
            arena: Vec::new(),
            var_table: VarTable::default(),
            intern_map: HashMap::new(),
            symbols: Vec::new(),
            named_symbols: HashMap::new(),
            _brand: PhantomData,
        })
    }
}

impl<'id> Context<'id> {
    /// Returns (number of expressions, number of symbols, number of named symbols).
    pub fn stats(&self) -> (usize, usize, usize) {
        (
            self.arena.len(),
            self.symbols.len(),
            self.named_symbols.len(),
        )
    }

    // -----------------------------------------------------------------------
    // Safe internal accessors
    // -----------------------------------------------------------------------

    /// Get an arena node by `ExprId`. All `ExprId`s are created by this
    /// context, so this is always valid.
    fn get_node(&self, id: ExprId) -> &SExprNode<'id> {
        &self.get_entry(id).node
    }

    fn get_entry(&self, id: ExprId) -> &Entry<'id> {
        #[expect(
            clippy::indexing_slicing,
            reason = "ExprId is always a valid arena index created by this context"
        )]
        &self.arena[id.0 as usize]
    }

    /// Get a symbol entry. All Symbols are created by this context's
    /// `mk_symbol`.
    fn get_symbol_entry(&self, sym: Symbol<'id>) -> &(String, Typ) {
        #[expect(
            clippy::indexing_slicing,
            reason = "Symbol<'id> is always a valid index created by this context"
        )]
        &self.symbols[sym.0 as usize]
    }

    /// Get a slice element by index (for `mk_add`/`mk_or` etc. with
    /// `len == 1`).
    fn first_of<T: Copy>(slice: &[T]) -> T {
        #[expect(clippy::indexing_slicing, reason = "caller checks len >= 1")]
        slice[0]
    }

    // -----------------------------------------------------------------------
    // Interning
    // -----------------------------------------------------------------------

    /// Intern a node: if it already exists, return the existing ID; otherwise
    /// allocate a new slot in the arena.
    fn intern(&mut self, node: SExprNode<'id>) -> ExprId {
        if let Some(&id) = self.intern_map.get(&node) {
            return id;
        }
        #[expect(
            clippy::expect_used,
            reason = "documented on `Context`: more than u32::MAX nodes is unsupported"
        )]
        let id =
            ExprId(u32::try_from(self.arena.len()).expect("Context: more than u32::MAX nodes"));
        debug_assert!(
            match &node {
                SExprNode::Exists(_, typ, body) | SExprNode::Forall(_, typ, body) =>
                    self.check_bound_var(*typ, *body).is_ok(),
                _ => true,
            },
            "ill-typed quantifier body"
        );
        let typ = self.node_typ(&node);
        let vars = self.node_vars(&node);
        self.arena.push(Entry {
            node: node.clone(),
            typ,
            vars,
        });
        self.intern_map.insert(node, id);
        id
    }

    /// Look up the node for a given `ExprId`.
    pub(crate) fn node(&self, id: ExprId) -> &SExprNode<'id> {
        self.get_node(id)
    }

    /// Crate-internal interning entry point for substitution etc.
    ///
    /// Unlike the public constructors, this does not check types or sorts:
    /// callers must ensure each child has the sort and type the node kind
    /// requires (arithmetic operands for arithmetic nodes and comparisons,
    /// `Int` operands for `Mod`, `Select` and `Store`, formulas for Boolean
    /// connectives and `ite` conditions, branches of the same sort, and
    /// arguments matching the symbol's parameters for `App`), and quantifier
    /// bodies must use the bound variable only at the binder's type (checked
    /// in debug builds). A body may use other variables at two types: the
    /// conflict remains visible at the root, as [`Context::check_vars`]
    /// reports it.
    /// Otherwise a later `view_*` may panic or a type may be wrong.
    pub(crate) fn intern_node(&mut self, node: SExprNode<'id>) -> ExprId {
        self.intern(node)
    }

    /// Classify an `ExprId` into a typed `Expr` handle (crate-internal).
    pub(crate) fn id_to_expr_pub(&self, id: ExprId) -> Expr<'id> {
        self.id_to_expr(id)
    }

    /// The arithmetic term with index `index` (see [`ArithTerm::index`]),
    /// or `None` if this context has no such term.
    pub fn arith_term_by_index(&self, index: u32) -> Option<ArithTerm<'id>> {
        let id = ExprId(index);
        let in_arena = usize::try_from(index).is_ok_and(|i| i < self.arena.len());
        (in_arena && matches!(self.id_typ(id), TypFo::Int | TypFo::Real)).then(|| self.arith(id))
    }

    // -----------------------------------------------------------------------
    // Helper: wrap ExprId into typed handles
    // -----------------------------------------------------------------------

    fn arith(&self, id: ExprId) -> ArithTerm<'id> {
        ArithTerm {
            id,
            _phantom: PhantomData,
        }
    }

    fn arr(&self, id: ExprId) -> ArrTerm<'id> {
        ArrTerm {
            id,
            _phantom: PhantomData,
        }
    }

    fn formula(&self, id: ExprId) -> Formula<'id> {
        Formula {
            id,
            _phantom: PhantomData,
        }
    }

    // -----------------------------------------------------------------------
    // Symbols
    // -----------------------------------------------------------------------

    /// Create a fresh symbol with the given name and type.
    ///
    /// Multiple calls with the same name and type produce distinct symbols.
    /// Names are only for printing: they need not be unique or nonempty.
    ///
    /// # Panics
    ///
    /// Panics if the context already has `2^32` symbols, a capacity limit
    /// (like that on nodes; see [`Context`]).
    pub fn mk_symbol(&mut self, name: &str, typ: Typ) -> Symbol<'id> {
        #[expect(clippy::expect_used, reason = "documented panic")]
        let idx = u32::try_from(self.symbols.len()).expect("Context: more than 2^32 symbols");
        self.symbols.push((name.to_string(), typ));
        Symbol(idx, PhantomData)
    }

    /// Register a named symbol. The name must be unique within this context.
    ///
    /// Returns the new symbol.
    ///
    /// # Errors
    ///
    /// Returns [`NameAlreadyRegistered`] if `name` is already registered.
    ///
    /// # Panics
    ///
    /// Panics if the context already has `2^32` symbols (see
    /// [`Context::mk_symbol`]).
    pub fn register_named_symbol(
        &mut self,
        name: &str,
        typ: Typ,
    ) -> Result<Symbol<'id>, NameAlreadyRegistered> {
        if self.named_symbols.contains_key(name) {
            return Err(NameAlreadyRegistered {
                name: name.to_string(),
            });
        }
        let sym = self.mk_symbol(name, typ);
        self.named_symbols.insert(name.to_string(), sym);
        Ok(sym)
    }

    /// Check whether a name is already registered.
    pub fn is_registered_name(&self, name: &str) -> bool {
        self.named_symbols.contains_key(name)
    }

    /// Retrieve the symbol associated with a name. Returns `None` if not registered.
    pub fn get_named_symbol(&self, name: &str) -> Option<Symbol<'id>> {
        self.named_symbols.get(name).copied()
    }

    /// Get the name of a symbol. Returns `None` for ordinary (non-named) symbols.
    pub fn symbol_name(&self, sym: Symbol<'id>) -> Option<&str> {
        let name = &self.get_symbol_entry(sym).0;
        (self.named_symbols.get(name.as_str()) == Some(&sym)).then_some(name.as_str())
    }

    /// Get the display name of a symbol (always available, unlike `symbol_name`).
    pub fn show_symbol(&self, sym: Symbol<'id>) -> &str {
        &self.get_symbol_entry(sym).0
    }

    /// Every symbol of this context, in order of creation.
    pub fn symbols_iter(&self) -> impl Iterator<Item = Symbol<'id>> + '_ {
        (0..self.symbols.len())
            .filter_map(|i| u32::try_from(i).ok().map(|i| Symbol(i, PhantomData)))
    }

    /// The symbol with the given [`index`](Symbol::index), if this context
    /// has one.
    pub fn symbol_by_index(&self, index: u32) -> Option<Symbol<'id>> {
        let exists = usize::try_from(index).is_ok_and(|i| i < self.symbols.len());
        exists.then_some(Symbol(index, PhantomData))
    }

    /// Get the type of a symbol.
    pub fn typ_symbol(&self, sym: Symbol<'id>) -> &Typ {
        &self.get_symbol_entry(sym).1
    }

    /// Create a fresh symbol with the same name and type as `sym`.
    pub fn dup_symbol(&mut self, sym: Symbol<'id>) -> Symbol<'id> {
        let entry = self.get_symbol_entry(sym).clone();
        self.mk_symbol(&entry.0, entry.1)
    }

    // -----------------------------------------------------------------------
    // Term constructors
    // -----------------------------------------------------------------------

    /// Create a rational literal.
    pub fn mk_real(&mut self, q: QQ) -> ArithTerm<'id> {
        let id = self.intern(SExprNode::Real(q));
        self.arith(id)
    }

    /// Create an integer literal from a 64-bit int.
    pub fn mk_int(&mut self, n: i64) -> ArithTerm<'id> {
        self.mk_real(QQ::of_i64(n))
    }

    /// The zero constant.
    pub fn mk_zero(&mut self) -> ArithTerm<'id> {
        self.mk_real(QQ::zero())
    }

    /// The one constant.
    pub fn mk_one(&mut self) -> ArithTerm<'id> {
        self.mk_real(QQ::one())
    }

    /// Create a sum. An empty list yields zero.
    pub fn mk_add(&mut self, terms: &[ArithTerm<'id>]) -> ArithTerm<'id> {
        match terms.len() {
            0 => self.mk_zero(),
            1 => Self::first_of(terms),
            _ => {
                let ids: Vec<ExprId> = terms.iter().map(|t| t.id).collect();
                let id = self.intern(SExprNode::Add(ids));
                self.arith(id)
            }
        }
    }

    /// Create a product. An empty list yields one.
    pub fn mk_mul(&mut self, terms: &[ArithTerm<'id>]) -> ArithTerm<'id> {
        match terms.len() {
            0 => self.mk_one(),
            1 => Self::first_of(terms),
            _ => {
                let ids: Vec<ExprId> = terms.iter().map(|t| t.id).collect();
                let id = self.intern(SExprNode::Mul(ids));
                self.arith(id)
            }
        }
    }

    /// Real-valued division.
    pub fn mk_div(&mut self, a: ArithTerm<'id>, b: ArithTerm<'id>) -> ArithTerm<'id> {
        let id = self.intern(SExprNode::Div(a.id, b.id));
        self.arith(id)
    }

    /// Integer division: `a / b` rounded to an integer according to
    /// `rounding` (see [`Rounding`]).
    ///
    /// Both arguments must be `Int`, as in SMT-LIB. With [`Context::mk_mod`]
    /// in the same mode, `a = b * idiv(a, b) + mod(a, b)`.
    /// [`Rounding::Euclid`] is SMT-LIB's `div`. As in SMT-LIB, the value when
    /// `b` is zero is unspecified.
    ///
    /// # Errors
    ///
    /// Returns [`IntArgError`] if `a` or `b` is not `Int`.
    pub fn mk_idiv(
        &mut self,
        a: ArithTerm<'id>,
        b: ArithTerm<'id>,
        rounding: Rounding,
    ) -> Result<ArithTerm<'id>, IntArgError> {
        self.check_int_args(IntOp::Idiv, &[(0, a), (1, b)])?;
        Ok(self.mk_idiv_unchecked(a, b, rounding))
    }

    fn mk_idiv_unchecked(
        &mut self,
        a: ArithTerm<'id>,
        b: ArithTerm<'id>,
        rounding: Rounding,
    ) -> ArithTerm<'id> {
        let div = self.mk_div(a, b);
        match rounding {
            Rounding::Floor => self.mk_floor(div),
            Rounding::Truncate => self.mk_truncate(div),
            Rounding::Euclid => match self.view_arith_term(b) {
                // Rounding depends only on the sign of `b`: resolve it now
                // when `b` is a literal.
                ArithTermView::Real(k) if k.is_negative() => self.mk_ceiling(div),
                ArithTermView::Real(_) => self.mk_floor(div),
                _ => {
                    let zero = self.mk_zero();
                    let b_nonneg = self.mk_leq(zero, b);
                    let floor = self.mk_floor(div);
                    let ceiling = self.mk_ceiling(div);
                    self.mk_arith_ite(b_nonneg, floor, ceiling)
                }
            },
        }
    }

    /// The remainder of [`Context::mk_idiv`] in the same mode: `a - b *
    /// idiv(a, b)`.
    ///
    /// Both arguments must be `Int`, as in SMT-LIB. [`Rounding::Euclid`] is
    /// SMT-LIB's `mod` (`0 <= mod(a, b) < |b|`) and is a primitive node; the
    /// other modes are expressed in terms of [`Context::mk_idiv`]. As in
    /// SMT-LIB, the value when `b` is zero is unspecified.
    ///
    /// # Errors
    ///
    /// Returns [`IntArgError`] if `a` or `b` is not `Int`.
    pub fn mk_mod(
        &mut self,
        a: ArithTerm<'id>,
        b: ArithTerm<'id>,
        rounding: Rounding,
    ) -> Result<ArithTerm<'id>, IntArgError> {
        self.check_int_args(IntOp::Mod, &[(0, a), (1, b)])?;
        Ok(match rounding {
            Rounding::Euclid => {
                let id = self.intern(SExprNode::Mod(a.id, b.id));
                self.arith(id)
            }
            Rounding::Floor | Rounding::Truncate => {
                let q = self.mk_idiv_unchecked(a, b, rounding);
                let bq = self.mk_mul(&[b, q]);
                self.mk_sub(a, bq)
            }
        })
    }

    /// Check that each `(index, term)` is `Int`; otherwise report the first
    /// that is not as argument `index` of `op`.
    fn check_int_args(
        &self,
        op: IntOp,
        args: &[(usize, ArithTerm<'id>)],
    ) -> Result<(), IntArgError> {
        for &(index, t) in args {
            if self.arith_term_typ(t) != TypArith::Int {
                return Err(IntArgError { op, index });
            }
        }
        Ok(())
    }

    /// Unary negation.
    pub fn mk_neg(&mut self, a: ArithTerm<'id>) -> ArithTerm<'id> {
        let id = self.intern(SExprNode::Neg(a.id));
        self.arith(id)
    }

    /// Subtraction: `a - b`.
    pub fn mk_sub(&mut self, a: ArithTerm<'id>, b: ArithTerm<'id>) -> ArithTerm<'id> {
        let neg_b = self.mk_neg(b);
        self.mk_add(&[a, neg_b])
    }

    /// Floor (round toward negative infinity).
    pub fn mk_floor(&mut self, a: ArithTerm<'id>) -> ArithTerm<'id> {
        let id = self.intern(SExprNode::Floor(a.id));
        self.arith(id)
    }

    /// Ceiling: ceil(a) = -floor(-a).
    pub fn mk_ceiling(&mut self, a: ArithTerm<'id>) -> ArithTerm<'id> {
        let neg = self.mk_neg(a);
        let floor = self.mk_floor(neg);
        self.mk_neg(floor)
    }

    /// Truncate: remove fractional part, rounding toward zero.
    pub fn mk_truncate(&mut self, a: ArithTerm<'id>) -> ArithTerm<'id> {
        let zero = self.mk_zero();
        let geq_zero = self.mk_leq(zero, a);
        let floor = self.mk_floor(a);
        let ceil = self.mk_ceiling(a);
        self.mk_arith_ite(geq_zero, floor, ceil)
    }

    /// Power: `a^n` for non-negative integer exponent.
    ///
    /// Builds a product of `n` copies of `a`, so its size is linear in `n`.
    pub fn mk_pow(&mut self, a: ArithTerm<'id>, n: u32) -> ArithTerm<'id> {
        if n == 0 {
            return self.mk_one();
        }
        let factors = vec![a; n as usize];
        self.mk_mul(&factors)
    }

    // -----------------------------------------------------------------------
    // Array constructors
    // -----------------------------------------------------------------------

    /// Array select: `a[i]`, which has type `Int`.
    ///
    /// Arrays map `Int` to `Int`, so `idx` must be `Int`.
    ///
    /// # Errors
    ///
    /// Returns [`IntArgError`] (argument 1) if `idx` is not `Int`.
    pub fn mk_select(
        &mut self,
        arr: ArrTerm<'id>,
        idx: ArithTerm<'id>,
    ) -> Result<ArithTerm<'id>, IntArgError> {
        self.check_int_args(IntOp::Select, &[(1, idx)])?;
        let id = self.intern(SExprNode::Select(arr.id, idx.id));
        Ok(self.arith(id))
    }

    /// Array store: `a[i := v]`.
    ///
    /// Arrays map `Int` to `Int`, so `idx` and `val` must be `Int`.
    ///
    /// # Errors
    ///
    /// Returns [`IntArgError`] (argument 1 or 2) if `idx` or `val` is not
    /// `Int`.
    pub fn mk_store(
        &mut self,
        arr: ArrTerm<'id>,
        idx: ArithTerm<'id>,
        val: ArithTerm<'id>,
    ) -> Result<ArrTerm<'id>, IntArgError> {
        self.check_int_args(IntOp::Store, &[(1, idx), (2, val)])?;
        let id = self.intern(SExprNode::Store(arr.id, idx.id, val.id));
        Ok(self.arr(id))
    }

    // -----------------------------------------------------------------------
    // Formula constructors
    // -----------------------------------------------------------------------

    /// The constant `true`.
    pub fn mk_true(&mut self) -> Formula<'id> {
        let id = self.intern(SExprNode::True);
        self.formula(id)
    }

    /// The constant `false`.
    pub fn mk_false(&mut self) -> Formula<'id> {
        let id = self.intern(SExprNode::False);
        self.formula(id)
    }

    /// Conjunction. An empty list yields `true`.
    pub fn mk_and(&mut self, formulas: &[Formula<'id>]) -> Formula<'id> {
        match formulas.len() {
            0 => self.mk_true(),
            1 => Self::first_of(formulas),
            _ => {
                let ids: Vec<ExprId> = formulas.iter().map(|f| f.id).collect();
                let id = self.intern(SExprNode::And(ids));
                self.formula(id)
            }
        }
    }

    /// Disjunction. An empty list yields `false`.
    pub fn mk_or(&mut self, formulas: &[Formula<'id>]) -> Formula<'id> {
        match formulas.len() {
            0 => self.mk_false(),
            1 => Self::first_of(formulas),
            _ => {
                let ids: Vec<ExprId> = formulas.iter().map(|f| f.id).collect();
                let id = self.intern(SExprNode::Or(ids));
                self.formula(id)
            }
        }
    }

    /// Negation.
    pub fn mk_not(&mut self, a: Formula<'id>) -> Formula<'id> {
        let id = self.intern(SExprNode::Not(a.id));
        self.formula(id)
    }

    /// Arithmetic equality: `a = b`.
    pub fn mk_eq(&mut self, a: ArithTerm<'id>, b: ArithTerm<'id>) -> Formula<'id> {
        let id = self.intern(SExprNode::Eq(a.id, b.id));
        self.formula(id)
    }

    /// Less-than: `a < b`.
    pub fn mk_lt(&mut self, a: ArithTerm<'id>, b: ArithTerm<'id>) -> Formula<'id> {
        let id = self.intern(SExprNode::Lt(a.id, b.id));
        self.formula(id)
    }

    /// Less-than-or-equal: `a <= b`.
    pub fn mk_leq(&mut self, a: ArithTerm<'id>, b: ArithTerm<'id>) -> Formula<'id> {
        let id = self.intern(SExprNode::Leq(a.id, b.id));
        self.formula(id)
    }

    /// Array equality.
    pub fn mk_arr_eq(&mut self, a: ArrTerm<'id>, b: ArrTerm<'id>) -> Formula<'id> {
        let id = self.intern(SExprNode::ArrEq(a.id, b.id));
        self.formula(id)
    }

    /// Build an arithmetic comparison atom from an `ArithCmp` tag.
    pub fn mk_compare(
        &mut self,
        cmp: ArithCmp,
        a: ArithTerm<'id>,
        b: ArithTerm<'id>,
    ) -> Formula<'id> {
        match cmp {
            ArithCmp::Eq => self.mk_eq(a, b),
            ArithCmp::Leq => self.mk_leq(a, b),
            ArithCmp::Lt => self.mk_lt(a, b),
        }
    }

    /// Universal quantification (de Bruijn): `body`'s variable 0 is bound.
    ///
    /// `name` is only for printing, but it is part of the expression:
    /// alpha-equivalent formulas with different binder names are different
    /// handles.
    ///
    /// # Errors
    ///
    /// Returns [`VarTypeError::Binder`] if `body` uses the bound variable at a
    /// type other than `typ`, and [`VarTypeError::Conflict`] if it uses any
    /// variable at two different types.
    pub fn mk_forall(
        &mut self,
        name: &str,
        typ: TypFo,
        body: Formula<'id>,
    ) -> Result<Formula<'id>, VarTypeError> {
        self.check_binder(typ, body.id)?;
        let id = self.intern(SExprNode::Forall(name.to_string(), typ, body.id));
        Ok(self.formula(id))
    }

    /// Existential quantification (de Bruijn): `body`'s variable 0 is bound.
    ///
    /// `name` is only for printing, but it is part of the expression:
    /// alpha-equivalent formulas with different binder names are different
    /// handles.
    ///
    /// # Errors
    ///
    /// Returns [`VarTypeError::Binder`] if `body` uses the bound variable at a
    /// type other than `typ`, and [`VarTypeError::Conflict`] if it uses any
    /// variable at two different types.
    pub fn mk_exists(
        &mut self,
        name: &str,
        typ: TypFo,
        body: Formula<'id>,
    ) -> Result<Formula<'id>, VarTypeError> {
        self.check_binder(typ, body.id)?;
        let id = self.intern(SExprNode::Exists(name.to_string(), typ, body.id));
        Ok(self.formula(id))
    }

    /// Implication: `a => b` is `!a || b`.
    pub fn mk_if(&mut self, a: Formula<'id>, b: Formula<'id>) -> Formula<'id> {
        let not_a = self.mk_not(a);
        self.mk_or(&[not_a, b])
    }

    /// Bi-implication: `a <=> b` is `(a => b) && (b => a)`.
    pub fn mk_iff(&mut self, a: Formula<'id>, b: Formula<'id>) -> Formula<'id> {
        let fwd = self.mk_if(a, b);
        let bwd = self.mk_if(b, a);
        self.mk_and(&[fwd, bwd])
    }

    // -----------------------------------------------------------------------
    // Generic constructors
    // -----------------------------------------------------------------------

    /// Create a constant: the application of `sym` to no arguments.
    ///
    /// # Errors
    ///
    /// Returns [`AppError::Arity`] if `sym` is a function symbol that takes
    /// arguments.
    pub fn mk_const(&mut self, sym: Symbol<'id>) -> Result<Expr<'id>, AppError> {
        self.mk_app(sym, &[])
    }

    /// Create the application of `sym` to `args`.
    ///
    /// A symbol of type `Fun(params, _)` takes `params.len()` arguments; a
    /// symbol of any other type takes none. Each argument's type must be a
    /// subtype of its parameter's type (`int` is a subtype of `real`).
    ///
    /// # Errors
    ///
    /// Returns [`AppError::Arity`] if the number of arguments is wrong, and
    /// [`AppError::ArgType`] if an argument's type is not a subtype of its
    /// parameter's.
    pub fn mk_app(&mut self, sym: Symbol<'id>, args: &[Expr<'id>]) -> Result<Expr<'id>, AppError> {
        let params: &[TypFo] = match self.typ_symbol(sym) {
            Typ::Fun(params, _) => params,
            Typ::Int | Typ::Real | Typ::Bool | Typ::Arr => &[],
        };
        if params.len() != args.len() {
            return Err(AppError::Arity {
                symbol: self.get_symbol_entry(sym).0.clone(),
                expected: params.len(),
                found: args.len(),
            });
        }
        for (index, (param, arg)) in params.iter().zip(args).enumerate() {
            let found = self.id_typ(arg.id());
            if !is_subtype(found, *param) {
                return Err(AppError::ArgType {
                    symbol: self.get_symbol_entry(sym).0.clone(),
                    index,
                    expected: *param,
                    found,
                });
            }
        }
        let ids: Vec<ExprId> = args.iter().map(|e| e.id()).collect();
        let id = self.intern(SExprNode::App(sym, ids));
        Ok(self.id_to_expr(id))
    }

    /// Create a de Bruijn variable: index 0 refers to the innermost
    /// enclosing quantifier, and indices beyond the enclosing quantifiers are
    /// free.
    ///
    /// Indices must be small enough that substitution can shift them under
    /// binders without exceeding `u32::MAX`; substitution panics otherwise.
    ///
    /// A variable should be used at a single type throughout an expression.
    /// This is checked when it is bound (see [`Context::mk_forall`]) and by
    /// [`Context::check_vars`], not here.
    pub fn mk_var(&mut self, index: u32, typ: TypFo) -> Expr<'id> {
        let id = self.intern(SExprNode::Var(index, typ));
        self.id_to_expr(id)
    }

    /// If-then-else for formulas.
    pub fn mk_formula_ite(
        &mut self,
        cond: Formula<'id>,
        then_: Formula<'id>,
        else_: Formula<'id>,
    ) -> Formula<'id> {
        let id = self.intern(SExprNode::Ite(cond.id, then_.id, else_.id));
        self.formula(id)
    }

    /// If-then-else for arithmetic terms.
    pub fn mk_arith_ite(
        &mut self,
        cond: Formula<'id>,
        then_: ArithTerm<'id>,
        else_: ArithTerm<'id>,
    ) -> ArithTerm<'id> {
        let id = self.intern(SExprNode::Ite(cond.id, then_.id, else_.id));
        self.arith(id)
    }

    /// If-then-else for array terms.
    pub fn mk_arr_ite(
        &mut self,
        cond: Formula<'id>,
        then_: ArrTerm<'id>,
        else_: ArrTerm<'id>,
    ) -> ArrTerm<'id> {
        let id = self.intern(SExprNode::Ite(cond.id, then_.id, else_.id));
        self.arr(id)
    }

    // -----------------------------------------------------------------------
    // Type queries
    // -----------------------------------------------------------------------

    /// Get the first-order type of an expression.
    pub fn expr_typ(&self, expr: impl Into<Expr<'id>>) -> TypFo {
        self.id_typ(expr.into().id())
    }

    fn id_typ(&self, id: ExprId) -> TypFo {
        self.get_entry(id).typ
    }

    /// The cached free variables of a node.
    pub(crate) fn id_vars(&self, id: ExprId) -> Vars {
        self.get_entry(id).vars
    }

    /// Is de Bruijn variable `index` free in the node `id`? Takes time
    /// linear in the number of its free variables.
    pub(crate) fn has_free_var(&self, id: ExprId, index: u32) -> bool {
        self.var_table
            .iter(self.id_vars(id))
            .any(|(i, _)| i == index)
    }

    /// The first free variable of `sub` that is not a free variable of
    /// `sup` with the same type, if any.
    pub(crate) fn new_free_var(&self, sub: ExprId, sup: ExprId) -> Option<u32> {
        self.var_table
            .not_contained(self.id_vars(sub), self.id_vars(sup))
    }

    /// Compute the free variables of a node about to be interned, from the
    /// cached free variables of its children.
    fn node_vars(&mut self, node: &SExprNode<'id>) -> Vars {
        match node {
            SExprNode::Var(index, typ) => self.var_table.var(*index, *typ),
            SExprNode::Exists(_, _, body) | SExprNode::Forall(_, _, body) => {
                self.var_table.bind(self.id_vars(*body)).1
            }
            _ => {
                let mut parts = Vec::new();
                node.for_each_child(|c| {
                    let v = self.id_vars(c);
                    if !v.is_empty() {
                        parts.push(v);
                    }
                });
                self.var_table.union(&parts)
            }
        }
    }

    /// Check that `body` may be the body of a quantifier binding a variable
    /// of type `typ`: it uses no variable at two types, and uses variable 0
    /// (if at all) at type `typ`.
    fn check_binder(&self, typ: TypFo, body: ExprId) -> Result<(), VarTypeError> {
        if let Some(e) = self.var_table.conflict(self.id_vars(body)) {
            return Err(e);
        }
        self.check_bound_var(typ, body)
    }

    /// Check that `body` uses variable 0 (if at all) only at type `typ`.
    /// Once bound, the variable's uses are no longer visible, so this is
    /// the invariant every quantifier node must satisfy.
    fn check_bound_var(&self, typ: TypFo, body: ExprId) -> Result<(), VarTypeError> {
        match self.var_table.bind(self.id_vars(body)).0 {
            None => Ok(()),
            Some(VarTyp::One(found)) if found == typ => Ok(()),
            Some(VarTyp::One(found)) => Err(VarTypeError::Binder {
                expected: typ,
                found,
            }),
            Some(VarTyp::Conflict(first, second)) => Err(VarTypeError::Conflict {
                index: 0,
                first,
                second,
            }),
        }
    }

    /// Compute the type of a node about to be interned, from the cached types
    /// of its children. This follows SRK's typing rules: integral literals are
    /// `Int`, and `+`, `*`, `mod`, `-` and arithmetic `ite` are `Int` iff all
    /// their arithmetic operands are `Int`.
    fn node_typ(&self, node: &SExprNode<'id>) -> TypFo {
        let join = |a: TypFo, b: TypFo| match (a, b) {
            (TypFo::Int, TypFo::Int) => TypFo::Int,
            _ => TypFo::Real,
        };
        match node {
            SExprNode::Real(q) => {
                if q.is_integer() {
                    TypFo::Int
                } else {
                    TypFo::Real
                }
            }
            SExprNode::Floor(_) | SExprNode::Select(..) => TypFo::Int,
            SExprNode::Div(..) => TypFo::Real,
            SExprNode::Neg(a) => self.id_typ(*a),
            SExprNode::Add(cs) | SExprNode::Mul(cs) => cs
                .iter()
                .fold(TypFo::Int, |acc, c| join(acc, self.id_typ(*c))),
            SExprNode::Mod(a, b) => join(self.id_typ(*a), self.id_typ(*b)),
            SExprNode::Var(_, typ) => *typ,
            SExprNode::App(sym, _) => match self.typ_symbol(*sym) {
                Typ::Fun(_, cod) => *cod,
                Typ::Int => TypFo::Int,
                Typ::Real => TypFo::Real,
                Typ::Bool => TypFo::Bool,
                Typ::Arr => TypFo::Arr,
            },
            SExprNode::Store(..) => TypFo::Arr,
            SExprNode::True
            | SExprNode::False
            | SExprNode::And(_)
            | SExprNode::Or(_)
            | SExprNode::Not(_)
            | SExprNode::Eq(..)
            | SExprNode::Leq(..)
            | SExprNode::Lt(..)
            | SExprNode::ArrEq(..)
            | SExprNode::Exists(..)
            | SExprNode::Forall(..) => TypFo::Bool,
            SExprNode::Ite(_, then_branch, else_branch) => {
                match (self.id_typ(*then_branch), self.id_typ(*else_branch)) {
                    (t @ (TypFo::Int | TypFo::Real), e @ (TypFo::Int | TypFo::Real)) => join(t, e),
                    (t, _) => t,
                }
            }
        }
    }

    // -----------------------------------------------------------------------
    // Classify an ExprId into a typed handle
    // -----------------------------------------------------------------------

    fn id_to_expr(&self, id: ExprId) -> Expr<'id> {
        match self.id_typ(id) {
            TypFo::Int | TypFo::Real => Expr::ArithTerm(self.arith(id)),
            TypFo::Arr => Expr::ArrTerm(self.arr(id)),
            TypFo::Bool => Expr::Formula(self.formula(id)),
        }
    }

    // -----------------------------------------------------------------------
    // Expression size & free variables
    // -----------------------------------------------------------------------

    /// Count the number of unique sub-expression nodes in `expr`.
    pub fn size(&self, expr: impl Into<Expr<'id>>) -> usize {
        let mut size = 0;
        traverse::visit(self, expr.into().id(), |_| size += 1);
        size
    }

    /// Collect the set of constant and function symbols that appear in `expr`.
    pub fn symbols(&self, expr: impl Into<Expr<'id>>) -> SymbolSet<'id> {
        let mut result = SymbolSet::new();
        traverse::visit(self, expr.into().id(), |id| {
            if let SExprNode::App(sym, _) = self.get_node(id) {
                result.insert(*sym);
            }
        });
        result
    }

    /// The free de Bruijn variables of `expr`, with their types.
    ///
    /// Indices are relative to `expr` itself: a variable with index `v`
    /// under `d` quantifiers is reported as `v - d`, and variables bound by a
    /// quantifier inside `expr` are not reported. Takes time linear in the
    /// number of free variables: they are cached when the expression is
    /// built.
    ///
    /// # Errors
    ///
    /// Returns [`VarTypeError::Conflict`] if a free variable is used at two
    /// different types.
    pub fn free_vars(
        &self,
        expr: impl Into<Expr<'id>>,
    ) -> Result<BTreeMap<u32, TypFo>, VarTypeError> {
        let expr = expr.into();
        self.check_vars(expr)?;
        Ok(self
            .var_table
            .iter(self.id_vars(expr.id()))
            .filter_map(|(i, t)| match t {
                VarTyp::One(t) => Some((i, t)),
                VarTyp::Conflict(..) => None,
            })
            .collect())
    }

    /// Does `expr` have no free variables? Takes constant time.
    pub fn is_closed(&self, expr: impl Into<Expr<'id>>) -> bool {
        self.id_vars(expr.into().id()).is_empty()
    }

    /// Check that no free variable of `expr` is used at two different types.
    /// Takes constant time when there is no conflict; reporting one takes
    /// time linear in the number of free variables.
    ///
    /// Bound variables need no check: every quantifier uses its bound
    /// variable only at the binder's type, and a conflict on any other
    /// variable of a quantifier's body is a conflict on a free variable of
    /// the quantified formula.
    ///
    /// # Errors
    ///
    /// Returns [`VarTypeError::Conflict`] for a free variable of `expr` that
    /// is used at two different types.
    pub fn check_vars(&self, expr: impl Into<Expr<'id>>) -> Result<(), VarTypeError> {
        match self.var_table.conflict(self.id_vars(expr.into().id())) {
            Some(e) => Err(e),
            None => Ok(()),
        }
    }

    // -----------------------------------------------------------------------
    // View methods -- destructure into typed views for pattern matching
    // -----------------------------------------------------------------------

    /// Destructure an arithmetic term.
    pub fn view_arith_term(&self, t: ArithTerm<'id>) -> ArithTermView<'id> {
        match self.get_node(t.id) {
            SExprNode::Real(q) => ArithTermView::Real(q.clone()),
            SExprNode::App(sym, args) => {
                ArithTermView::App(*sym, args.iter().map(|id| self.id_to_expr(*id)).collect())
            }
            SExprNode::Var(idx, typ) => {
                let arith_typ = match typ {
                    TypFo::Int => TypArith::Int,
                    _ => TypArith::Real,
                };
                ArithTermView::Var(*idx, arith_typ)
            }
            SExprNode::Add(cs) => ArithTermView::Add(cs.iter().map(|id| self.arith(*id)).collect()),
            SExprNode::Mul(cs) => ArithTermView::Mul(cs.iter().map(|id| self.arith(*id)).collect()),
            SExprNode::Div(a, b) => ArithTermView::Div(self.arith(*a), self.arith(*b)),
            SExprNode::Mod(a, b) => ArithTermView::Mod(self.arith(*a), self.arith(*b)),
            SExprNode::Floor(a) => ArithTermView::Floor(self.arith(*a)),
            SExprNode::Neg(a) => ArithTermView::Neg(self.arith(*a)),
            SExprNode::Select(arr, idx) => ArithTermView::Select(self.arr(*arr), self.arith(*idx)),
            SExprNode::Ite(cond, then_, else_) => {
                ArithTermView::Ite(self.formula(*cond), self.arith(*then_), self.arith(*else_))
            }
            #[expect(
                clippy::unreachable,
                reason = "ArithTerm<'id> is only constructed by mk_* APIs that intern arith-sorted SExprNodes; reaching this arm means an ill-typed handle was forged or the invariant is broken."
            )]
            _ => unreachable!("view_arith_term: non-arithmetic SExprNode under ArithTerm handle"),
        }
    }

    /// Destructure an array term.
    pub fn view_arr_term(&self, t: ArrTerm<'id>) -> ArrTermView<'id> {
        match self.get_node(t.id) {
            SExprNode::App(sym, args) => {
                ArrTermView::App(*sym, args.iter().map(|id| self.id_to_expr(*id)).collect())
            }
            SExprNode::Var(idx, _) => ArrTermView::Var(*idx),
            SExprNode::Store(arr, idx, val) => {
                ArrTermView::Store(self.arr(*arr), self.arith(*idx), self.arith(*val))
            }
            SExprNode::Ite(cond, then_, else_) => {
                ArrTermView::Ite(self.formula(*cond), self.arr(*then_), self.arr(*else_))
            }
            #[expect(
                clippy::unreachable,
                reason = "ArrTerm<'id> is only constructed by mk_* APIs that intern array-sorted SExprNodes; reaching this arm means an ill-typed handle was forged or the invariant is broken."
            )]
            _ => unreachable!("view_arr_term: non-array SExprNode under ArrTerm handle"),
        }
    }

    /// Destructure a formula.
    pub fn view_formula(&self, f: Formula<'id>) -> FormulaView<'id> {
        match self.get_node(f.id) {
            SExprNode::True => FormulaView::True,
            SExprNode::False => FormulaView::False,
            SExprNode::And(cs) => FormulaView::And(cs.iter().map(|id| self.formula(*id)).collect()),
            SExprNode::Or(cs) => FormulaView::Or(cs.iter().map(|id| self.formula(*id)).collect()),
            SExprNode::Not(a) => FormulaView::Not(self.formula(*a)),
            SExprNode::Exists(name, typ, body) => {
                FormulaView::Quantify(Quantifier::Exists, name.clone(), *typ, self.formula(*body))
            }
            SExprNode::Forall(name, typ, body) => {
                FormulaView::Quantify(Quantifier::Forall, name.clone(), *typ, self.formula(*body))
            }
            SExprNode::Eq(a, b) => {
                FormulaView::Atom(Atom::Arith(ArithCmp::Eq, self.arith(*a), self.arith(*b)))
            }
            SExprNode::Leq(a, b) => {
                FormulaView::Atom(Atom::Arith(ArithCmp::Leq, self.arith(*a), self.arith(*b)))
            }
            SExprNode::Lt(a, b) => {
                FormulaView::Atom(Atom::Arith(ArithCmp::Lt, self.arith(*a), self.arith(*b)))
            }
            SExprNode::ArrEq(a, b) => FormulaView::Atom(Atom::ArrEq(self.arr(*a), self.arr(*b))),
            SExprNode::App(sym, args) => {
                let exprs: Vec<Expr<'id>> = args.iter().map(|id| self.id_to_expr(*id)).collect();
                FormulaView::Proposition(Proposition::App(*sym, exprs))
            }
            SExprNode::Var(idx, _) => FormulaView::Proposition(Proposition::Var(*idx)),
            SExprNode::Ite(cond, then_, else_) => FormulaView::Ite(
                self.formula(*cond),
                self.formula(*then_),
                self.formula(*else_),
            ),
            #[expect(
                clippy::unreachable,
                reason = "Formula<'id> is only constructed by mk_* APIs that intern bool-sorted SExprNodes; reaching this arm means an ill-typed handle was forged or the invariant is broken."
            )]
            _ => unreachable!("view_formula: non-boolean SExprNode under Formula handle"),
        }
    }

    /// Get the `TypArith` for an arithmetic term.
    pub fn arith_term_typ(&self, t: ArithTerm<'id>) -> TypArith {
        match self.id_typ(t.id) {
            TypFo::Int => TypArith::Int,
            _ => TypArith::Real,
        }
    }

    /// Get the `TypTerm` for a generic term.
    pub fn term_typ(&self, t: Term<'id>) -> TypTerm {
        match t {
            Term::Arith(a) => match self.arith_term_typ(a) {
                TypArith::Int => TypTerm::Int,
                TypArith::Real => TypTerm::Real,
            },
            Term::Arr(_) => TypTerm::Arr,
        }
    }
}

/// Error returned by [`Context::register_named_symbol`] when the name is
/// already in use.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct NameAlreadyRegistered {
    /// The name that is already registered.
    pub name: String,
}

impl std::fmt::Display for NameAlreadyRegistered {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "the name `{}` is already registered", self.name)
    }
}

impl std::error::Error for NameAlreadyRegistered {}

/// Error returned by [`Context::mk_app`] and [`Context::mk_const`] when the
/// arguments don't match the symbol's type.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum AppError {
    /// The symbol named `symbol` takes `expected` arguments but was given
    /// `found`.
    Arity {
        /// The symbol's display name.
        symbol: String,
        /// The number of parameters of the symbol's type.
        expected: usize,
        /// The number of arguments given.
        found: usize,
    },
    /// Argument `index` has type `found`, which is not a subtype of the
    /// parameter type `expected`.
    ArgType {
        /// The symbol's display name.
        symbol: String,
        /// The position of the argument, counting from 0.
        index: usize,
        /// The parameter's type.
        expected: TypFo,
        /// The argument's type.
        found: TypFo,
    },
}

impl std::fmt::Display for AppError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            AppError::Arity {
                symbol,
                expected,
                found,
            } => write!(
                f,
                "symbol `{symbol}` takes {expected} argument(s) but was given {found}"
            ),
            AppError::ArgType {
                symbol,
                index,
                expected,
                found,
            } => write!(
                f,
                "argument {index} of symbol `{symbol}` has type {found}, expected {expected}"
            ),
        }
    }
}

impl std::error::Error for AppError {}

/// Error returned by [`Context::mk_idiv`], [`Context::mk_mod`],
/// [`Context::mk_select`] and [`Context::mk_store`] when an argument that
/// must be `Int` is not.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct IntArgError {
    /// The operation.
    pub op: IntOp,
    /// Which argument (counting from 0) is not `Int`.
    pub index: usize,
}

impl std::fmt::Display for IntArgError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(
            f,
            "argument {} of `{}` must have type int, but has type real",
            self.index, self.op
        )
    }
}

impl std::error::Error for IntArgError {}

/// An operation whose arguments must be `Int`; see [`IntArgError`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum IntOp {
    /// [`Context::mk_idiv`].
    Idiv,
    /// [`Context::mk_mod`].
    Mod,
    /// [`Context::mk_select`].
    Select,
    /// [`Context::mk_store`].
    Store,
}

impl std::fmt::Display for IntOp {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            IntOp::Idiv => "idiv",
            IntOp::Mod => "mod",
            IntOp::Select => "select",
            IntOp::Store => "store",
        })
    }
}

#[cfg(test)]
mod properties {
    use proptest::prelude::*;

    use super::AppError;
    use crate::num::testing::{frac, rounding};
    use crate::num::{Rounding, QQ};
    use crate::syntax::substitute_const;
    use crate::syntax::testing::{arith, formula, model, term, with_fixture, Fixture, MAX_VAR};
    use crate::syntax::{
        ArithTermView, Context, Expr, Formula, FormulaView, Proposition, Quantifier, Typ, TypArith,
        TypFo, VarTypeError,
    };
    use std::collections::BTreeSet;

    fn is_int<'id>(fx: &Fixture<'id>, t: crate::syntax::ArithTerm<'id>) -> bool {
        fx.ctx.arith_term_typ(t) == TypArith::Int
    }

    fn typ_fo() -> impl Strategy<Value = TypFo> {
        prop_oneof![
            Just(TypFo::Int),
            Just(TypFo::Real),
            Just(TypFo::Bool),
            Just(TypFo::Arr),
        ]
    }

    /// A symbol type: either a base type or a function type.
    fn symbol_typ() -> impl Strategy<Value = Typ> {
        prop_oneof![
            typ_fo().prop_map(Typ::from),
            (prop::collection::vec(typ_fo(), 0..4), typ_fo())
                .prop_map(|(params, cod)| Typ::Fun(params, cod)),
        ]
    }

    /// An expression whose type is exactly `typ`.
    fn expr_of_typ<'id>(fx: &mut Fixture<'id>, typ: TypFo) -> Expr<'id> {
        match typ {
            TypFo::Int => fx.ctx.mk_int(1).into(),
            TypFo::Real => fx.ctx.mk_real(frac(1, 2)).into(),
            TypFo::Bool => fx.ctx.mk_true().into(),
            TypFo::Arr => {
                let a = fx.ctx.mk_symbol("arr", Typ::Arr);
                fx.constant(a)
            }
        }
    }

    /// `arg` may be passed where `param` is expected: equal types, or Int
    /// where Real is expected.
    fn accepts(param: TypFo, arg: TypFo) -> bool {
        param == arg || (arg == TypFo::Int && param == TypFo::Real)
    }

    /// A recipe for a formula whose de Bruijn variables have arbitrary
    /// types, so that some uses are inconsistent.
    #[derive(Debug, Clone)]
    enum VarF {
        BoolVar(u32),
        /// `sum(vars) <= 0`, each variable `Int` (false) or `Real` (true).
        Leq(Vec<(u32, bool)>),
        And(Vec<VarF>),
        Exists(TypFo, Box<VarF>),
    }

    fn var_formula() -> impl Strategy<Value = VarF> {
        let leaf = prop_oneof![
            (0..MAX_VAR).prop_map(VarF::BoolVar),
            prop::collection::vec((0..MAX_VAR, any::<bool>()), 1..3).prop_map(VarF::Leq),
        ];
        leaf.prop_recursive(4, 24, 3, |inner| {
            prop_oneof![
                prop::collection::vec(inner.clone(), 1..3).prop_map(VarF::And),
                (
                    prop_oneof![Just(TypFo::Int), Just(TypFo::Real), Just(TypFo::Bool)],
                    inner
                )
                    .prop_map(|(t, f)| VarF::Exists(t, Box::new(f))),
            ]
        })
    }

    /// Reference semantics: the `(index, type)` pairs of the free variable
    /// occurrences of `f`, or the error building it should report: a
    /// quantifier whose body uses a variable at two types, or the bound
    /// variable at a type other than the binder's.
    fn var_occurrences(f: &VarF) -> Result<BTreeSet<(u32, TypFo)>, VarTypeError> {
        match f {
            VarF::BoolVar(i) => Ok(BTreeSet::from([(*i, TypFo::Bool)])),
            VarF::Leq(vs) => Ok(vs
                .iter()
                .map(|&(i, real)| (i, if real { TypFo::Real } else { TypFo::Int }))
                .collect()),
            VarF::And(fs) => {
                let mut all = BTreeSet::new();
                for f in fs {
                    all.extend(var_occurrences(f)?);
                }
                Ok(all)
            }
            VarF::Exists(typ, body) => {
                let occ = var_occurrences(body)?;
                for (&(i, a), &(j, b)) in occ.iter().zip(occ.iter().skip(1)) {
                    if i == j {
                        return Err(VarTypeError::Conflict {
                            index: i,
                            first: a,
                            second: b,
                        });
                    }
                }
                if let Some(&(_, found)) = occ.iter().find(|&&(i, t)| i == 0 && t != *typ) {
                    return Err(VarTypeError::Binder {
                        expected: *typ,
                        found,
                    });
                }
                Ok(occ
                    .into_iter()
                    .filter_map(|(i, t)| i.checked_sub(1).map(|i| (i, t)))
                    .collect())
            }
        }
    }

    fn build_var_formula<'id>(
        ctx: &mut Context<'id>,
        f: &VarF,
    ) -> Result<Formula<'id>, VarTypeError> {
        Ok(match f {
            VarF::BoolVar(i) => crate::syntax::testing::as_formula(ctx.mk_var(*i, TypFo::Bool)),
            VarF::Leq(vs) => {
                let ts: Vec<_> = vs
                    .iter()
                    .map(|&(i, real)| {
                        arith(ctx.mk_var(i, if real { TypFo::Real } else { TypFo::Int }))
                    })
                    .collect();
                let sum = ctx.mk_add(&ts);
                let zero = ctx.mk_zero();
                ctx.mk_leq(sum, zero)
            }
            VarF::And(fs) => {
                let fs = fs
                    .iter()
                    .map(|f| build_var_formula(ctx, f))
                    .collect::<Result<Vec<_>, _>>()?;
                ctx.mk_and(&fs)
            }
            VarF::Exists(typ, body) => {
                let body = build_var_formula(ctx, body)?;
                ctx.mk_exists("x", *typ, body)?
            }
        })
    }

    /// The kind of a `VarTypeError`, and for a conflict its index.
    fn error_kind(e: VarTypeError) -> Option<u32> {
        match e {
            VarTypeError::Conflict { index, .. } => Some(index),
            VarTypeError::Binder { .. } => None,
        }
    }

    proptest! {
        /// `size` counts distinct nodes: a new root adds one, and sharing a
        /// subexpression adds nothing.
        #[test]
        fn size_counts_distinct_nodes(phi in formula(), psi in formula()) {
            with_fixture(|fx| {
                let (phi, psi) = (fx.formula(&phi), fx.formula(&psi));
                let not_phi = fx.ctx.mk_not(phi);
                let both = fx.ctx.mk_formula_ite(not_phi, phi, psi);
                let same = fx.ctx.mk_formula_ite(not_phi, phi, phi);
                let ctx = &fx.ctx;
                let size = |f| ctx.size(Expr::Formula(f));
                prop_assert_eq!(size(not_phi), size(phi) + 1);
                // phi is a subterm of !phi, so it is shared, not counted twice.
                prop_assert_eq!(size(same), size(not_phi) + 1);
                prop_assert!(size(both) <= size(not_phi) + size(psi) + 1);
                prop_assert!(size(both) > size(not_phi).max(size(psi)));
                Ok(())
            })?;
        }

        /// Hash-consing: building the same expression twice yields the same
        /// handle and allocates nothing new.
        #[test]
        fn hash_consing(phi in formula()) {
            with_fixture(|fx| {
                let (a, b) = (fx.formula(&phi), fx.formula(&phi));
                prop_assert_eq!(a, b);
                let before = fx.ctx.stats().0;
                let _ = fx.formula(&phi);
                prop_assert_eq!(fx.ctx.stats().0, before);
                Ok(())
            })?;
        }

        /// Views are faithful: rebuilding an expression from its view yields
        /// the same expression.
        #[test]
        fn views_round_trip(t in term(), phi in formula()) {
            with_fixture(|fx| {
                let t = fx.term(&t);
                let rebuilt = match fx.ctx.view_arith_term(t) {
                    ArithTermView::Real(q) => fx.ctx.mk_real(q),
                    ArithTermView::App(s, args) => arith(fx.ctx.mk_app(s, &args)?),
                    ArithTermView::Var(i, ty) => arith(fx.ctx.mk_var(i, ty.into())),
                    ArithTermView::Add(ts) => fx.ctx.mk_add(&ts),
                    ArithTermView::Mul(ts) => fx.ctx.mk_mul(&ts),
                    ArithTermView::Div(a, b) => fx.ctx.mk_div(a, b),
                    ArithTermView::Mod(a, b) => fx.ctx.mk_mod(a, b, Rounding::Euclid)?,
                    ArithTermView::Floor(a) => fx.ctx.mk_floor(a),
                    ArithTermView::Neg(a) => fx.ctx.mk_neg(a),
                    ArithTermView::Ite(c, a, b) => fx.ctx.mk_arith_ite(c, a, b),
                    ArithTermView::Select(a, i) => fx.ctx.mk_select(a, i)?,
                };
                prop_assert_eq!(rebuilt, t);

                let phi = fx.formula(&phi);
                let rebuilt = match fx.ctx.view_formula(phi) {
                    FormulaView::True => fx.ctx.mk_true(),
                    FormulaView::False => fx.ctx.mk_false(),
                    FormulaView::And(fs) => fx.ctx.mk_and(&fs),
                    FormulaView::Or(fs) => fx.ctx.mk_or(&fs),
                    FormulaView::Not(f) => fx.ctx.mk_not(f),
                    FormulaView::Quantify(Quantifier::Exists, n, ty, f) => fx.ctx.mk_exists(&n, ty, f)?,
                    FormulaView::Quantify(Quantifier::Forall, n, ty, f) => fx.ctx.mk_forall(&n, ty, f)?,
                    FormulaView::Atom(crate::syntax::Atom::Arith(c, a, b)) => fx.ctx.mk_compare(c, a, b),
                    FormulaView::Atom(crate::syntax::Atom::ArrEq(a, b)) => fx.ctx.mk_arr_eq(a, b),
                    FormulaView::Proposition(Proposition::App(s, args)) => {
                        crate::syntax::testing::as_formula(fx.ctx.mk_app(s, &args)?)
                    }
                    FormulaView::Proposition(Proposition::Var(i)) => {
                        crate::syntax::testing::as_formula(fx.ctx.mk_var(i, TypFo::Bool))
                    }
                    FormulaView::Ite(c, a, b) => fx.ctx.mk_formula_ite(c, a, b),
                };
                prop_assert_eq!(rebuilt, phi);
                Ok(())
            })?;
        }

        /// The documented units of the n-ary constructors.
        #[test]
        fn nary_units(t in term(), phi in formula()) {
            with_fixture(|fx| {
                let (t, phi) = (fx.term(&t), fx.formula(&phi));
                let (tt, ff, zero, one) = (fx.ctx.mk_true(), fx.ctx.mk_false(), fx.ctx.mk_zero(), fx.ctx.mk_one());
                prop_assert_eq!(fx.ctx.mk_and(&[]), tt);
                prop_assert_eq!(fx.ctx.mk_or(&[]), ff);
                prop_assert_eq!(fx.ctx.mk_add(&[]), zero);
                prop_assert_eq!(fx.ctx.mk_mul(&[]), one);
                prop_assert_eq!(fx.ctx.mk_and(&[phi]), phi);
                prop_assert_eq!(fx.ctx.mk_or(&[phi]), phi);
                prop_assert_eq!(fx.ctx.mk_add(&[t]), t);
                prop_assert_eq!(fx.ctx.mk_mul(&[t]), t);
                Ok(())
            })?;
        }

        /// `symbols` is exactly the set of symbols the expression mentions:
        /// replacing a symbol changes the expression iff it is in the set.
        #[test]
        fn symbols_are_exactly_those_mentioned(phi in formula()) {
            with_fixture(|fx| {
                let phi = fx.formula(&phi);
                let syms = fx.ctx.symbols(phi);
                let all: Vec<_> = fx.all_symbols();
                let fresh_int = fx.ctx.mk_symbol("fresh", Typ::Int);
                let fresh_bool = fx.ctx.mk_symbol("fresh_p", Typ::Bool);
                let fresh_arr = fx.ctx.mk_symbol("fresh_a", Typ::Arr);
                let consts: Vec<_> = all.iter().map(|s| (*s, fx.constant(*s))).collect();
                let (fi, fb, fa) = (fx.constant(fresh_int), fx.constant(fresh_bool), fx.constant(fresh_arr));
                prop_assert!(syms.iter().all(|s| all.contains(s)));
                for s in &all {
                    let target = *s;
                    let replace = |x| {
                        if x != target {
                            return consts.iter().find(|(c, _)| *c == x).map_or(fi, |(_, e)| *e);
                        }
                        match consts.iter().find(|(c, _)| *c == x) {
                            Some((_, Expr::Formula(_))) => fb,
                            Some((_, Expr::ArrTerm(_))) => fa,
                            _ => fi,
                        }
                    };
                    let replaced = substitute_const(&mut fx.ctx, &replace, phi.into())?;
                    prop_assert_eq!(replaced != phi.into(), syms.contains(s));
                }
                Ok(())
            })?;
        }

        /// Named symbols: registration makes a name resolvable, names are
        /// unique, and only the registered symbol is "named" by it.
        #[test]
        fn named_symbols(names in prop::collection::btree_set("[a-z]{1,3}", 1..5)) {
            with_fixture(|fx| {
                for name in &names {
                    let unnamed = fx.ctx.mk_symbol(name, Typ::Int);
                    prop_assert!(!fx.ctx.is_registered_name(name));
                    let named = fx.ctx.register_named_symbol(name, Typ::Real);
                    prop_assert!(named.is_ok());
                    let Ok(named) = named else { continue };
                    prop_assert!(fx.ctx.is_registered_name(name));
                    prop_assert_eq!(fx.ctx.get_named_symbol(name), Some(named));
                    prop_assert_eq!(fx.ctx.symbol_name(named), Some(name.as_str()));
                    prop_assert_eq!(fx.ctx.symbol_name(unnamed), None);
                    prop_assert_eq!(fx.ctx.typ_symbol(named), &Typ::Real);
                    prop_assert!(fx.ctx.register_named_symbol(name, Typ::Int).is_err());
                    prop_assert_eq!(fx.ctx.get_named_symbol(name), Some(named));
                }
                Ok(())
            })?;
        }

        /// `dup_symbol` makes a distinct symbol with the same name and type.
        #[test]
        fn dup_symbol(name in "[a-z]{1,3}", int in any::<bool>()) {
            with_fixture(|fx| {
                let ty = if int { Typ::Int } else { Typ::Real };
                let s = fx.ctx.mk_symbol(&name, ty.clone());
                let d = fx.ctx.dup_symbol(s);
                prop_assert_ne!(s, d);
                prop_assert_eq!(fx.ctx.show_symbol(d), name.as_str());
                prop_assert_eq!(fx.ctx.typ_symbol(d), &ty);
                Ok(())
            })?;
        }

        /// A literal has type Int exactly when its value is an integer.
        #[test]
        fn literal_type_is_int_iff_integral(n in -100_i64..100, d in 1_i64..10) {
            with_fixture(|fx| {
                let q = frac(n, d);
                let t = fx.ctx.mk_real(q.clone());
                prop_assert_eq!(is_int(fx, t), q.is_integer());
                Ok(())
            })?;
        }

        /// Soundness of the Int type: under any assignment of integers to
        /// Int-typed symbols and variables, an Int-typed term evaluates to an
        /// integer.
        #[test]
        fn int_typed_terms_evaluate_to_integers(t in term(), m in model()) {
            with_fixture(|fx| {
                let t = fx.term(&t);
                let m = fx.model(&m);
                if is_int(fx, t) {
                    prop_assert!(fx.value(&m, t).is_integer());
                }
                Ok(())
            })?;
        }

        /// `mk_app` succeeds exactly when the argument count matches the
        /// symbol's parameters and each argument's type is accepted by its
        /// parameter; the result then has the symbol's result type. Errors
        /// report a genuine mismatch.
        #[test]
        fn mk_app_checks_arity_and_types(
            typ in symbol_typ(),
            arg_typs in prop::collection::vec(typ_fo(), 0..4),
        ) {
            with_fixture(|fx| {
                let sym = fx.ctx.mk_symbol("f", typ.clone());
                let args: Vec<_> = arg_typs.iter().map(|t| expr_of_typ(fx, *t)).collect();
                let (params, cod) = match &typ {
                    Typ::Fun(params, cod) => (params.clone(), *cod),
                    Typ::Int => (Vec::new(), TypFo::Int),
                    Typ::Real => (Vec::new(), TypFo::Real),
                    Typ::Bool => (Vec::new(), TypFo::Bool),
                    Typ::Arr => (Vec::new(), TypFo::Arr),
                };
                let well_typed = params.len() == arg_typs.len()
                    && params.iter().zip(&arg_typs).all(|(p, a)| accepts(*p, *a));
                match fx.ctx.mk_app(sym, &args) {
                    Ok(e) => {
                        prop_assert!(well_typed);
                        prop_assert_eq!(fx.ctx.expr_typ(e), cod);
                    }
                    Err(AppError::Arity { symbol, expected, found }) => {
                        prop_assert_eq!(symbol.as_str(), "f");
                        prop_assert_eq!(expected, params.len());
                        prop_assert_eq!(found, arg_typs.len());
                        prop_assert_ne!(expected, found);
                    }
                    Err(AppError::ArgType { symbol, index, expected, found }) => {
                        prop_assert_eq!(symbol.as_str(), "f");
                        prop_assert_eq!(params.get(index), Some(&expected));
                        prop_assert_eq!(arg_typs.get(index), Some(&found));
                        prop_assert!(!accepts(expected, found));
                    }
                }
                // `mk_const` is application to no arguments.
                prop_assert_eq!(fx.ctx.mk_const(sym).is_ok(), params.is_empty());
                Ok(())
            })?;
        }

        /// `idiv` and `mod` accept exactly `Int` operands.
        #[test]
        fn idiv_and_mod_require_int(a in term(), b in term(), rounding in rounding()) {
            with_fixture(|fx| {
                let (a, b) = (fx.term(&a), fx.term(&b));
                let ints = is_int(fx, a) && is_int(fx, b);
                prop_assert_eq!(fx.ctx.mk_idiv(a, b, rounding).is_ok(), ints);
                prop_assert_eq!(fx.ctx.mk_mod(a, b, rounding).is_ok(), ints);
                Ok(())
            })?;
        }

        /// `idiv` and `mod` denote `QQ::idiv` and `QQ::modulo` (whose
        /// rounding is specified in `num`) wherever the divisor is nonzero,
        /// for both literal and non-literal divisors, and `idiv` is Int.
        #[test]
        fn idiv_and_mod_follow_rounding(
            a in term(),
            b in term(),
            k in prop_oneof![-4_i64..=-1, 1_i64..=4],
            rounding in rounding(),
            m in model(),
        ) {
            with_fixture(|fx| {
                let (a, b) = (fx.term(&a), fx.term(&b));
                let (a, b) = (fx.floor_if_real(a), fx.floor_if_real(b));
                let k = fx.ctx.mk_int(k);
                let m = fx.model(&m);
                let va = fx.value(&m, a);
                for b in [k, b] {
                    let vb = fx.value(&m, b);
                    if vb.is_zero() {
                        // Unspecified, as in SMT-LIB.
                        continue;
                    }
                    let q = fx.ctx.mk_idiv(a, b, rounding)?;
                    let r = fx.ctx.mk_mod(a, b, rounding)?;
                    prop_assert!(is_int(fx, q));
                    prop_assert_eq!(fx.value(&m, q), QQ::of_zz(&va.idiv(&vb, rounding)));
                    prop_assert_eq!(fx.value(&m, r), va.modulo(&vb, rounding));
                }
                Ok(())
            })?;
        }

        /// `+`, `*` and arithmetic `ite` are Int exactly when all their
        /// arithmetic operands are Int (Int <: Real).
        #[test]
        fn arith_operators_join_types(a in term(), b in term()) {
            with_fixture(|fx| {
                let (a, b) = (fx.term(&a), fx.term(&b));
                let both_int = is_int(fx, a) && is_int(fx, b);
                let sum = fx.ctx.mk_add(&[a, b]);
                let prod = fx.ctx.mk_mul(&[a, b]);
                let c = fx.ctx.mk_leq(a, b);
                let ite = fx.ctx.mk_arith_ite(c, a, b);
                prop_assert_eq!(is_int(fx, sum), both_int);
                prop_assert_eq!(is_int(fx, prod), both_int);
                prop_assert_eq!(is_int(fx, ite), both_int);
                Ok(())
            })?;
        }

        /// Arrays map integers to integers, so `select` is Int.
        #[test]
        fn select_and_store_take_ints(i in term(), v in term()) {
            with_fixture(|fx| {
                let a = fx.ctx.mk_symbol("a", Typ::Arr);
                let Expr::ArrTerm(a) = fx.ctx.mk_const(a)? else {
                    return Err(TestCaseError::fail("array constant is not an ArrTerm"));
                };
                let (i, v) = (fx.term(&i), fx.term(&v));
                let (i_int, v_int) = (is_int(fx, i), is_int(fx, v));
                let sel = fx.ctx.mk_select(a, i);
                prop_assert_eq!(sel.is_ok(), i_int);
                if let Ok(sel) = sel {
                    prop_assert!(is_int(fx, sel));
                }
                prop_assert_eq!(fx.ctx.mk_store(a, i, v).is_ok(), i_int && v_int);
                Ok(())
            })?;
        }

        /// The meaning of a formula depends only on its free variables:
        /// changing the value of any variable outside `free_vars` does not
        /// change its truth value.
        #[test]
        fn free_vars_cover_all_dependencies(
            phi in formula(),
            m in model(),
            other in model(),
        ) {
            with_fixture(|fx| {
                let phi = fx.formula(&phi);
                let fv = fx.ctx.free_vars(phi)?;
                let m1 = fx.model(&m);
                let mut m2 = m1.clone();
                for ((i, v), w) in (0_u32..).zip(&mut m2.free).zip(other.free) {
                    if !fv.contains_key(&i) {
                        *v = w;
                    }
                }
                prop_assert_eq!(fx.holds(&m1, phi), fx.holds(&m2, phi));
                Ok(())
            })?;
        }

        /// The cached free variables agree with a reference traversal:
        /// building fails exactly when some quantifier's body is
        /// inconsistent (and with the same kind of error, at the same
        /// variable), and otherwise `free_vars`, `check_vars` and `is_closed`
        /// report the free variable occurrences.
        #[test]
        fn free_vars_match_reference(f in var_formula()) {
            Context::scope(|mut ctx| {
                let expected = var_occurrences(&f);
                let built = build_var_formula(&mut ctx, &f);
                let phi = match (built, expected) {
                    (Err(e), Err(r)) => {
                        prop_assert_eq!(error_kind(e), error_kind(r));
                        return Ok(());
                    }
                    (Ok(phi), Ok(occ)) => (phi, occ),
                    (built, expected) => {
                        return Err(TestCaseError::fail(format!("{built:?} but expected {expected:?}")));
                    }
                };
                let (phi, occ) = phi;
                let phi: Expr<'_> = phi.into();
                prop_assert_eq!(ctx.is_closed(phi), occ.is_empty());
                let conflict = occ
                    .iter()
                    .zip(occ.iter().skip(1))
                    .find_map(|(&(i, _), &(j, _))| (i == j).then_some(i));
                match conflict {
                    Some(index) => {
                        let err = ctx.check_vars(phi).err().and_then(error_kind);
                        prop_assert_eq!(err, Some(index));
                        prop_assert!(ctx.free_vars(phi).is_err());
                    }
                    None => {
                        prop_assert!(ctx.check_vars(phi).is_ok());
                        let fv: BTreeSet<(u32, TypFo)> = ctx.free_vars(phi)?.into_iter().collect();
                        prop_assert_eq!(fv, occ);
                    }
                }
                Ok(())
            })?;
        }

        /// A quantifier binds index 0 of its body and shifts the rest down.
        #[test]
        fn free_vars_under_binder(phi in formula()) {
            with_fixture(|fx| {
                let body = fx.formula(&phi);
                let ex = fx.ctx.mk_exists("x", TypFo::Int, body)?;
                let mut expected: Vec<(u32, TypFo)> = fx
                    .ctx
                    .free_vars(body)?
                    .into_iter()
                    .filter_map(|(i, t)| i.checked_sub(1).map(|i| (i, t)))
                    .collect();
                let mut actual: Vec<(u32, TypFo)> = fx.ctx.free_vars(ex)?.into_iter().collect();
                expected.sort();
                actual.sort();
                prop_assert_eq!(actual, expected);
                Ok(())
            })?;
        }
    }
}
