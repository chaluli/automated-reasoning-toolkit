//! Test support: random expression generators and a reference evaluator.
//!
//! Expressions are generated as context-free *recipes* ([`TermR`],
//! [`FormulaR`]) by proptest strategies, then built into a [`Fixture`]'s
//! context. The evaluator gives formulas a semantics, so properties can be
//! stated as "transformation X preserves meaning" instead of pinning the
//! exact syntactic output of the current implementation.
//!
//! Quantifiers are evaluated over finite domains ([`int_domain`],
//! [`real_domain`], and both Booleans). This is a
//! sound way to test meaning-preserving transformations: every rewrite we
//! check (De Morgan, quantifier duality, substitution, ...) is valid in all
//! structures, including one whose quantifiers range over a finite set.

#![expect(clippy::panic, reason = "test-only code; failures should be loud")]

use proptest::prelude::*;

use crate::num::testing::{frac, rounding};

use crate::num::{Rounding, QQ};

use super::{
    ArithCmp, ArithTerm, ArithTermView, Atom, Context, Expr, Formula, FormulaView, Proposition,
    Quantifier, Symbol, Typ, TypFo,
};

/// Number of symbols of each sort in a fixture.
pub(crate) const NSYMS: usize = 2;

/// Types of the free variables generated: free variable `i` (counting from
/// outside every generated binder) has type `FREE_TYPS[i]`.
pub(crate) const FREE_TYPS: [TypFo; 3] = [TypFo::Int, TypFo::Real, TypFo::Bool];

/// Free de Bruijn indices generated are in `0..MAX_VAR`.
#[expect(clippy::cast_possible_truncation, reason = "FREE_TYPS is tiny")]
pub(crate) const MAX_VAR: u32 = FREE_TYPS.len() as u32;

/// Quantifier domain for `Int`, used by the evaluator.
pub(crate) fn int_domain() -> std::ops::RangeInclusive<i64> {
    -2..=2
}

/// Quantifier domain for `Real`: a superset of the `Int` domain, with
/// non-integers between its points.
pub(crate) fn real_domain() -> Vec<QQ> {
    [(-2, 1), (-1, 1), (-1, 2), (0, 1), (1, 2), (1, 1), (2, 1)]
        .into_iter()
        .map(|(n, d)| frac(n, d))
        .collect()
}

/// The values a variable of type `typ` ranges over in the evaluator.
fn domain(typ: TypFo) -> Vec<Val> {
    match typ {
        TypFo::Int => int_domain().map(|v| Val::Num(QQ::of_i64(v))).collect(),
        TypFo::Real => real_domain().into_iter().map(Val::Num).collect(),
        TypFo::Bool => vec![Val::Bool(false), Val::Bool(true)],
        TypFo::Arr => panic!("evaluator does not support array variables"),
    }
}

// ---------------------------------------------------------------------------
// Recipes
// ---------------------------------------------------------------------------

/// A recipe for an arithmetic term. Integer symbols and literals are `Int`;
/// real symbols and fractional literals introduce reals.
#[derive(Debug, Clone)]
pub(crate) enum TermR {
    IntConst(usize),
    RealConst(usize),
    Lit(i64, i64),
    /// The `k`-th arithmetic variable in scope (modulo how many there are):
    /// bound ones innermost first, then the free ones of [`FREE_TYPS`].
    Var(usize),
    /// Sum of any number of terms, including none or one.
    Add(Vec<TermR>),
    /// Product of any number of terms, including none or one.
    Mul(Vec<TermR>),
    Neg(Box<TermR>),
    /// Real division; the divisor may be any term, including zero.
    Div(Box<TermR>, Box<TermR>),
    /// Integer division. Real operands are first floored, since `idiv`
    /// takes integers; the divisor may be zero.
    IDiv(Box<TermR>, Box<TermR>, Rounding),
    /// Remainder; operands as for [`TermR::IDiv`].
    Mod(Box<TermR>, Box<TermR>, Rounding),
    Floor(Box<TermR>),
    Ite(Box<FormulaR>, Box<TermR>, Box<TermR>),
}

/// A recipe for a formula.
#[derive(Debug, Clone)]
pub(crate) enum FormulaR {
    True,
    False,
    Prop(usize),
    /// The `k`-th Boolean variable in scope; see [`TermR::Var`].
    Var(usize),
    Cmp(ArithCmp, TermR, TermR),
    Not(Box<FormulaR>),
    And(Vec<FormulaR>),
    Or(Vec<FormulaR>),
    Exists(TypFo, Box<FormulaR>),
    Forall(TypFo, Box<FormulaR>),
    Ite(Box<FormulaR>, Box<FormulaR>, Box<FormulaR>),
}

/// A quantifier's variable type.
fn binder_typ() -> impl Strategy<Value = TypFo> {
    prop_oneof![Just(TypFo::Int), Just(TypFo::Real), Just(TypFo::Bool)]
}

fn cmp() -> impl Strategy<Value = ArithCmp> {
    prop_oneof![Just(ArithCmp::Eq), Just(ArithCmp::Leq), Just(ArithCmp::Lt)]
}

/// Which variable in scope a variable recipe picks; larger than the number
/// usually in scope, so every one can be chosen.
fn var_choice() -> impl Strategy<Value = usize> {
    0_usize..6
}

/// Argument counts for n-ary operators (`+`, `*`, `and`, `or`): the empty
/// and unary cases, which the builders treat specially, and longer lists.
pub(crate) fn arity() -> std::ops::RangeInclusive<usize> {
    0..=5
}

/// Formulas over the atoms `atom`: Boolean connectives, `ite` and
/// quantifiers of every type, up to `depth` deep. `and`/`or` take any
/// [`arity`]. Atoms are weighted
/// up, since comparisons are the common case.
fn formula_over(
    atom: impl Strategy<Value = FormulaR> + 'static,
    depth: u32,
    size: u32,
) -> impl Strategy<Value = FormulaR> {
    let leaf = prop_oneof![
        1 => Just(FormulaR::True),
        1 => Just(FormulaR::False),
        1 => (0..NSYMS).prop_map(FormulaR::Prop),
        1 => var_choice().prop_map(FormulaR::Var),
        4 => atom,
    ];
    leaf.prop_recursive(depth, size, 3, |inner| {
        prop_oneof![
            inner.clone().prop_map(|f| FormulaR::Not(Box::new(f))),
            prop::collection::vec(inner.clone(), arity()).prop_map(FormulaR::And),
            prop::collection::vec(inner.clone(), arity()).prop_map(FormulaR::Or),
            (binder_typ(), inner.clone()).prop_map(|(t, f)| FormulaR::Exists(t, Box::new(f))),
            (binder_typ(), inner.clone()).prop_map(|(t, f)| FormulaR::Forall(t, Box::new(f))),
            (inner.clone(), inner.clone(), inner).prop_map(|(c, t, e)| FormulaR::Ite(
                Box::new(c),
                Box::new(t),
                Box::new(e)
            )),
        ]
    })
}

pub(crate) fn term() -> impl Strategy<Value = TermR> {
    let leaf = prop_oneof![
        (0..NSYMS).prop_map(TermR::IntConst),
        (0..NSYMS).prop_map(TermR::RealConst),
        (-3_i64..=3, 1_i64..=3).prop_map(|(n, d)| TermR::Lit(n, d)),
        var_choice().prop_map(TermR::Var),
    ];
    leaf.prop_recursive(3, 24, 3, |inner| {
        // `ite` conditions: half comparisons, the usual case, and half small
        // formulas over the inner terms.
        let atom = (cmp(), inner.clone(), inner.clone())
            .prop_map(|(c, a, b)| FormulaR::Cmp(c, a, b))
            .boxed();
        let cond = prop_oneof![atom.clone(), formula_over(atom, 2, 6)];
        let bin = |inner: &BoxedStrategy<TermR>| (inner.clone(), inner.clone());
        // Divisors: half integer literals (zero included), as in linear
        // arithmetic, and half arbitrary terms.
        let divisor = prop_oneof![(-3_i64..=3).prop_map(|k| TermR::Lit(k, 1)), inner.clone()];
        let by = |inner: &BoxedStrategy<TermR>| (inner.clone(), divisor.clone());
        prop_oneof![
            prop::collection::vec(inner.clone(), arity()).prop_map(TermR::Add),
            prop::collection::vec(inner.clone(), arity()).prop_map(TermR::Mul),
            inner.clone().prop_map(|a| TermR::Neg(Box::new(a))),
            by(&inner).prop_map(|(a, b)| TermR::Div(Box::new(a), Box::new(b))),
            (by(&inner), rounding()).prop_map(|((a, b), r)| TermR::IDiv(
                Box::new(a),
                Box::new(b),
                r
            )),
            (by(&inner), rounding()).prop_map(|((a, b), r)| TermR::Mod(
                Box::new(a),
                Box::new(b),
                r
            )),
            inner.clone().prop_map(|a| TermR::Floor(Box::new(a))),
            (cond, bin(&inner)).prop_map(|(c, (t, e))| TermR::Ite(
                Box::new(c),
                Box::new(t),
                Box::new(e)
            )),
        ]
    })
}

pub(crate) fn formula() -> impl Strategy<Value = FormulaR> {
    let atom = (cmp(), term(), term()).prop_map(|(c, a, b)| FormulaR::Cmp(c, a, b));
    formula_over(atom, 4, 32)
}

/// A value of a first-order variable in the evaluator.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) enum Val {
    Num(QQ),
    Bool(bool),
}

/// A random model: values for the fixture's symbols and for free variables.
#[derive(Debug, Clone)]
pub(crate) struct ModelR {
    pub ints: Vec<i64>,
    pub reals: Vec<(i64, i64)>,
    pub props: Vec<bool>,
    /// Values of free variables `0, 1, ...`, of the types in [`FREE_TYPS`].
    pub free: Vec<Val>,
}

/// A random value of type `typ`.
fn value_of(typ: TypFo) -> BoxedStrategy<Val> {
    match typ {
        TypFo::Int => (-3_i64..=3).prop_map(|v| Val::Num(QQ::of_i64(v))).boxed(),
        TypFo::Real => (-3_i64..=3, 1_i64..=3)
            .prop_map(|(n, d)| Val::Num(frac(n, d)))
            .boxed(),
        TypFo::Bool => any::<bool>().prop_map(Val::Bool).boxed(),
        TypFo::Arr => panic!("models do not support array variables"),
    }
}

pub(crate) fn model() -> impl Strategy<Value = ModelR> {
    (
        prop::collection::vec(-3_i64..=3, NSYMS),
        prop::collection::vec((-3_i64..=3, 1_i64..=3), NSYMS),
        prop::collection::vec(any::<bool>(), NSYMS),
        FREE_TYPS.map(value_of).to_vec(),
    )
        .prop_map(|(ints, reals, props, free)| ModelR {
            ints,
            reals,
            props,
            free,
        })
}

// ---------------------------------------------------------------------------
// Fixture: a context plus symbols, able to build recipes
// ---------------------------------------------------------------------------

#[derive(Debug)]
pub(crate) struct Fixture<'id> {
    pub ctx: Context<'id>,
    pub ints: Vec<Symbol<'id>>,
    pub reals: Vec<Symbol<'id>>,
    pub props: Vec<Symbol<'id>>,
    /// Types of the binders enclosing the recipe being built, innermost
    /// last.
    scope: Vec<TypFo>,
}

/// Run `f` with a fresh fixture, in its own context scope.
pub(crate) fn with_fixture(
    f: impl for<'id> FnOnce(&mut Fixture<'id>) -> Result<(), TestCaseError>,
) -> Result<(), TestCaseError> {
    Context::scope(|ctx| f(&mut Fixture::new(ctx)))
}

impl<'id> Fixture<'id> {
    pub(crate) fn new(mut ctx: Context<'id>) -> Self {
        let ints = (0..NSYMS)
            .map(|i| ctx.mk_symbol(&format!("i{i}"), Typ::Int))
            .collect();
        let reals = (0..NSYMS)
            .map(|i| ctx.mk_symbol(&format!("r{i}"), Typ::Real))
            .collect();
        let props = (0..NSYMS)
            .map(|i| ctx.mk_symbol(&format!("p{i}"), Typ::Bool))
            .collect();
        Self {
            ctx,
            ints,
            reals,
            props,
            scope: Vec::new(),
        }
    }

    fn sym(syms: &[Symbol<'id>], i: usize) -> Symbol<'id> {
        match syms.get(i) {
            Some(s) => *s,
            None => panic!("symbol index {i} out of range"),
        }
    }

    /// The constant `sym`, which must be a non-function symbol.
    pub(crate) fn constant(&mut self, sym: Symbol<'id>) -> Expr<'id> {
        match self.ctx.mk_const(sym) {
            Ok(e) => e,
            Err(err) => panic!("fixture constant: {err}"),
        }
    }

    pub(crate) fn arith_const(&mut self, sym: Symbol<'id>) -> ArithTerm<'id> {
        arith(self.constant(sym))
    }

    /// The variable picked by a variable recipe: the `k`-th (modulo how
    /// many there are) of the variables in scope whose type satisfies
    /// `wanted`, as a de Bruijn index and type. Bound variables come first,
    /// innermost first, then the free variables of [`FREE_TYPS`].
    fn pick_var(&self, k: usize, wanted: impl Fn(TypFo) -> bool) -> (u32, TypFo) {
        let in_scope = self.scope.iter().rev().chain(&FREE_TYPS).copied();
        let candidates: Vec<(u32, TypFo)> = (0_u32..)
            .zip(in_scope)
            .filter(|(_, t)| wanted(*t))
            .collect();
        match candidates.get(k % candidates.len().max(1)) {
            Some(&v) => v,
            None => panic!("FREE_TYPS has no variable of the wanted type"),
        }
    }

    /// Build `body` under a binder of type `typ`.
    fn under_binder<T>(&mut self, typ: TypFo, body: impl FnOnce(&mut Self) -> T) -> T {
        self.scope.push(typ);
        let r = body(self);
        self.scope.pop();
        r
    }

    /// `t`, floored if it is real: `idiv` and `mod` take integers.
    pub(crate) fn int_term(&mut self, t: &TermR) -> ArithTerm<'id> {
        let t = self.term(t);
        self.floor_if_real(t)
    }

    /// `t` if it is `Int`, otherwise `floor(t)`.
    pub(crate) fn floor_if_real(&mut self, t: ArithTerm<'id>) -> ArithTerm<'id> {
        if self.ctx.arith_term_typ(t) == crate::syntax::TypArith::Int {
            t
        } else {
            self.ctx.mk_floor(t)
        }
    }

    pub(crate) fn term(&mut self, t: &TermR) -> ArithTerm<'id> {
        match t {
            TermR::IntConst(i) => self.arith_const(Self::sym(&self.ints, *i)),
            TermR::RealConst(i) => self.arith_const(Self::sym(&self.reals, *i)),
            TermR::Lit(n, d) => self.ctx.mk_real(frac(*n, *d)),
            TermR::Var(k) => {
                let (i, typ) = self.pick_var(*k, |t| matches!(t, TypFo::Int | TypFo::Real));
                arith(self.ctx.mk_var(i, typ))
            }
            TermR::Add(ts) => {
                let ts: Vec<_> = ts.iter().map(|t| self.term(t)).collect();
                self.ctx.mk_add(&ts)
            }
            TermR::Mul(ts) => {
                let ts: Vec<_> = ts.iter().map(|t| self.term(t)).collect();
                self.ctx.mk_mul(&ts)
            }
            TermR::Neg(a) => {
                let a = self.term(a);
                self.ctx.mk_neg(a)
            }
            TermR::Div(a, b) => {
                let (a, b) = (self.term(a), self.term(b));
                self.ctx.mk_div(a, b)
            }
            TermR::IDiv(a, b, r) => {
                let (a, b) = (self.int_term(a), self.int_term(b));
                let q = self.ctx.mk_idiv(a, b, *r);
                #[expect(clippy::expect_used, reason = "both operands are Int")]
                q.expect("idiv of Int operands")
            }
            TermR::Mod(a, b, r) => {
                let (a, b) = (self.int_term(a), self.int_term(b));
                let m = self.ctx.mk_mod(a, b, *r);
                #[expect(clippy::expect_used, reason = "both operands are Int")]
                m.expect("mod of Int operands")
            }
            TermR::Floor(a) => {
                let a = self.term(a);
                self.ctx.mk_floor(a)
            }
            TermR::Ite(c, t, e) => {
                let c = self.formula(c);
                let (t, e) = (self.term(t), self.term(e));
                self.ctx.mk_arith_ite(c, t, e)
            }
        }
    }

    pub(crate) fn formula(&mut self, f: &FormulaR) -> Formula<'id> {
        match f {
            FormulaR::True => self.ctx.mk_true(),
            FormulaR::False => self.ctx.mk_false(),
            FormulaR::Prop(i) => {
                let p = Self::sym(&self.props, *i);
                as_formula(self.constant(p))
            }
            FormulaR::Var(k) => {
                let (i, typ) = self.pick_var(*k, |t| t == TypFo::Bool);
                as_formula(self.ctx.mk_var(i, typ))
            }
            FormulaR::Cmp(c, a, b) => {
                let (a, b) = (self.term(a), self.term(b));
                self.ctx.mk_compare(*c, a, b)
            }
            FormulaR::Not(g) => {
                let g = self.formula(g);
                self.ctx.mk_not(g)
            }
            FormulaR::And(gs) => {
                let gs: Vec<_> = gs.iter().map(|g| self.formula(g)).collect();
                self.ctx.mk_and(&gs)
            }
            FormulaR::Or(gs) => {
                let gs: Vec<_> = gs.iter().map(|g| self.formula(g)).collect();
                self.ctx.mk_or(&gs)
            }
            FormulaR::Exists(typ, g) => {
                let g = self.under_binder(*typ, |fx| fx.formula(g));
                let q = self.ctx.mk_exists("x", *typ, g);
                #[expect(clippy::expect_used, reason = "recipes pick variables by type")]
                q.expect("well-typed quantifier")
            }
            FormulaR::Forall(typ, g) => {
                let g = self.under_binder(*typ, |fx| fx.formula(g));
                let q = self.ctx.mk_forall("x", *typ, g);
                #[expect(clippy::expect_used, reason = "recipes pick variables by type")]
                q.expect("well-typed quantifier")
            }
            FormulaR::Ite(c, t, e) => {
                let (c, t, e) = (self.formula(c), self.formula(t), self.formula(e));
                self.ctx.mk_formula_ite(c, t, e)
            }
        }
    }

    /// The model's value for symbol `sym`, if it is one of the fixture's
    /// numeric symbols.
    fn num_value(&self, m: &Model<'id>, sym: Symbol<'id>) -> QQ {
        if let Some(v) = m.consts.iter().find_map(|(s, v)| (*s == sym).then_some(v)) {
            return v.clone();
        }
        panic!("no value for symbol {sym:?}")
    }

    /// Instantiate a model recipe for this fixture's symbols.
    pub(crate) fn model(&self, m: &ModelR) -> Model<'id> {
        let mut consts = Vec::new();
        for (s, v) in self.ints.iter().zip(&m.ints) {
            consts.push((*s, QQ::of_i64(*v)));
        }
        for (s, (n, d)) in self.reals.iter().zip(&m.reals) {
            consts.push((*s, frac(*n, *d)));
        }
        Model {
            consts,
            props: self
                .props
                .iter()
                .copied()
                .zip(m.props.iter().copied())
                .collect(),
            free: m.free.clone(),
        }
    }

    // -----------------------------------------------------------------------
    // Reference evaluator
    // -----------------------------------------------------------------------

    /// Evaluate an arithmetic term. `env` holds the values of enclosing
    /// binders, innermost last; free variables are looked up in `m.free`.
    pub(crate) fn eval_term(&self, m: &Model<'id>, env: &mut Vec<Val>, t: ArithTerm<'id>) -> QQ {
        match self.ctx.view_arith_term(t) {
            ArithTermView::Real(q) => q,
            ArithTermView::App(sym, args) if args.is_empty() => self.num_value(m, sym),
            ArithTermView::Var(i, _) => match lookup_var(m, env, i) {
                Some(Val::Num(q)) => q,
                Some(Val::Bool(_)) => panic!("variable {i} is Bool, used as a number"),
                None => QQ::zero(),
            },
            ArithTermView::Add(ts) => ts
                .into_iter()
                .fold(QQ::zero(), |acc, t| acc + self.eval_term(m, env, t)),
            ArithTermView::Mul(ts) => ts
                .into_iter()
                .fold(QQ::one(), |acc, t| acc * self.eval_term(m, env, t)),
            // Division by zero is unspecified in SMT-LIB; this evaluator
            // fixes `a / 0 = 0` and `mod(a, 0) = a`, one of the allowed
            // interpretations.
            ArithTermView::Div(a, b) => {
                let (a, b) = (self.eval_term(m, env, a), self.eval_term(m, env, b));
                if b.is_zero() {
                    QQ::zero()
                } else {
                    a / b
                }
            }
            ArithTermView::Mod(a, b) => {
                let (a, b) = (self.eval_term(m, env, a), self.eval_term(m, env, b));
                if b.is_zero() {
                    a
                } else {
                    a.modulo(&b, Rounding::Euclid)
                }
            }
            ArithTermView::Floor(a) => QQ::of_zz(&self.eval_term(m, env, a).floor()),
            ArithTermView::Neg(a) => -self.eval_term(m, env, a),
            ArithTermView::Ite(c, t, e) => {
                if self.eval_formula(m, env, c) {
                    self.eval_term(m, env, t)
                } else {
                    self.eval_term(m, env, e)
                }
            }
            v @ (ArithTermView::App(..) | ArithTermView::Select(..)) => {
                panic!("evaluator does not support {v:?}")
            }
        }
    }

    /// Evaluate a formula; see [`Self::eval_term`] for `env`.
    pub(crate) fn eval_formula(&self, m: &Model<'id>, env: &mut Vec<Val>, f: Formula<'id>) -> bool {
        match self.ctx.view_formula(f) {
            FormulaView::True => true,
            FormulaView::False => false,
            FormulaView::And(fs) => fs.into_iter().all(|f| self.eval_formula(m, env, f)),
            FormulaView::Or(fs) => fs.into_iter().any(|f| self.eval_formula(m, env, f)),
            FormulaView::Not(f) => !self.eval_formula(m, env, f),
            FormulaView::Quantify(q, _, typ, body) => {
                let mut eval_at = |v: Val| {
                    env.push(v);
                    let r = self.eval_formula(m, env, body);
                    env.pop();
                    r
                };
                let mut values = domain(typ).into_iter();
                match q {
                    Quantifier::Exists => values.any(&mut eval_at),
                    Quantifier::Forall => values.all(&mut eval_at),
                }
            }
            FormulaView::Atom(Atom::Arith(cmp, a, b)) => {
                let (a, b) = (self.eval_term(m, env, a), self.eval_term(m, env, b));
                match cmp {
                    ArithCmp::Eq => a == b,
                    ArithCmp::Leq => a <= b,
                    ArithCmp::Lt => a < b,
                }
            }
            FormulaView::Proposition(Proposition::App(sym, args)) if args.is_empty() => {
                match m.props.iter().find(|(s, _)| *s == sym) {
                    Some((_, b)) => *b,
                    None => panic!("no value for proposition {sym:?}"),
                }
            }
            FormulaView::Proposition(Proposition::Var(i)) => match lookup_var(m, env, i) {
                Some(Val::Bool(b)) => b,
                Some(Val::Num(_)) => panic!("variable {i} is numeric, used as a formula"),
                None => false,
            },
            FormulaView::Ite(c, t, e) => {
                if self.eval_formula(m, env, c) {
                    self.eval_formula(m, env, t)
                } else {
                    self.eval_formula(m, env, e)
                }
            }
            v @ (FormulaView::Atom(Atom::ArrEq(..)) | FormulaView::Proposition(_)) => {
                panic!("evaluator does not support {v:?}")
            }
        }
    }

    /// Evaluate a closed-or-open formula at the top level.
    pub(crate) fn holds(&self, m: &Model<'id>, f: Formula<'id>) -> bool {
        self.eval_formula(m, &mut Vec::new(), f)
    }

    /// Evaluate a term at the top level.
    pub(crate) fn value(&self, m: &Model<'id>, t: ArithTerm<'id>) -> QQ {
        self.eval_term(m, &mut Vec::new(), t)
    }

    /// Evaluate a term or formula at the top level.
    pub(crate) fn eval(&self, m: &Model<'id>, e: Expr<'id>) -> Val {
        match e {
            Expr::ArithTerm(t) => Val::Num(self.value(m, t)),
            Expr::Formula(f) => Val::Bool(self.holds(m, f)),
            Expr::ArrTerm(_) => panic!("evaluator does not support arrays"),
        }
    }
}

/// A concrete interpretation of a fixture's symbols and free variables.
#[derive(Debug, Clone)]
pub(crate) struct Model<'id> {
    pub consts: Vec<(Symbol<'id>, QQ)>,
    pub props: Vec<(Symbol<'id>, bool)>,
    /// Values of free variables; indices past the end evaluate to zero or
    /// false.
    pub free: Vec<Val>,
}

impl<'id> Model<'id> {
    /// Override the value of numeric symbol `sym`.
    pub(crate) fn set_const(&mut self, sym: Symbol<'id>, v: QQ) {
        self.consts.retain(|(s, _)| *s != sym);
        self.consts.push((sym, v));
    }
}

/// The value of variable `i` under binders `env` (innermost last), or
/// `None` for a free variable past the end of `m.free`.
fn lookup_var(m: &Model<'_>, env: &[Val], i: u32) -> Option<Val> {
    let i = i as usize;
    match env.len().checked_sub(i + 1) {
        Some(j) => env.get(j).cloned(),
        None => m.free.get(i - env.len()).cloned(),
    }
}

pub(crate) fn arith<'id>(e: Expr<'id>) -> ArithTerm<'id> {
    match e {
        Expr::ArithTerm(t) => t,
        _ => panic!("expected an arithmetic term, got {e:?}"),
    }
}

pub(crate) fn as_formula<'id>(e: Expr<'id>) -> Formula<'id> {
    match e {
        Expr::Formula(f) => f,
        _ => panic!("expected a formula, got {e:?}"),
    }
}
