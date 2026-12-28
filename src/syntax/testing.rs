//! Test support: random expression generators and a reference evaluator.
//!
//! Expressions are generated as context-free *recipes* ([`TermR`],
//! [`FormulaR`]) by proptest strategies, then built into a [`Fixture`]'s
//! context. The evaluator gives formulas a semantics, so properties can be
//! stated as "transformation X preserves meaning" instead of pinning the
//! exact syntactic output of the current implementation.
//!
//! Quantifiers are evaluated over finite domains ([`Domains`]). This is a
//! sound way to test meaning-preserving transformations: every rewrite we
//! check (De Morgan, quantifier duality, substitution, ...) is valid in all
//! structures, including one whose quantifiers range over a finite set.

#![expect(clippy::panic, reason = "test-only code; failures should be loud")]

use proptest::prelude::*;

use crate::num::testing::{frac, rounding};

use crate::num::{Rounding, QQ};

use super::{
    ArithCmp, ArithTerm, ArithTermView, ArrTerm, ArrTermView, Atom, Context, Expr, Formula,
    FormulaView, Proposition, Quantifier, Symbol, Typ, TypFo,
};

/// Number of symbols of each sort in a fixture.
pub(crate) const NSYMS: usize = 2;

/// Types of the free variables generated: free variable `i` (counting from
/// outside every generated binder) has type `FREE_TYPS[i]`.
pub(crate) const FREE_TYPS: [TypFo; 3] = [TypFo::Int, TypFo::Real, TypFo::Bool];

/// Free de Bruijn indices generated are in `0..MAX_VAR`.
#[expect(clippy::cast_possible_truncation, reason = "FREE_TYPS is tiny")]
pub(crate) const MAX_VAR: u32 = FREE_TYPS.len() as u32;

/// The finite domains the evaluator's quantifiers range over.
///
/// Any non-empty domains give a sound test of a meaning-preserving
/// transformation, so tests may trade coverage for speed: [`Self::Small`]
/// makes formulas with long quantifier prefixes cheap to evaluate.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Domains {
    /// `Int` ranges over `-2..=2`; `Real` over the same points and the
    /// halves between `-1` and `1`.
    Full,
    /// `Int` ranges over `{0, 1}`; `Real` over `{0, 1/2, 1}`.
    Small,
}

impl Domains {
    /// The values a variable of type `typ` ranges over. The `Real` domain
    /// contains the `Int` domain, with non-integers between its points.
    pub(crate) fn values(self, typ: TypFo) -> Vec<Val> {
        let (ints, reals): (&[i64], &[(i64, i64)]) = match self {
            Self::Full => (
                &[-2, -1, 0, 1, 2],
                &[(-2, 1), (-1, 1), (-1, 2), (0, 1), (1, 2), (1, 1), (2, 1)],
            ),
            Self::Small => (&[0, 1], &[(0, 1), (1, 2), (1, 1)]),
        };
        match typ {
            TypFo::Int => ints.iter().map(|&v| Val::Num(QQ::of_i64(v))).collect(),
            TypFo::Real => reals.iter().map(|&(n, d)| Val::Num(frac(n, d))).collect(),
            TypFo::Bool => vec![Val::Bool(false), Val::Bool(true)],
            TypFo::Arr => panic!("evaluator does not support array variables"),
        }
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
    /// The `k`-th `Int` variable in scope; see [`TermR::Var`].
    IntVar(usize),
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
    /// An element of an array; a real index is floored.
    Select(Box<ArrR>, Box<TermR>),
}

/// A recipe for an array term (arrays map `Int` to `Int`).
#[derive(Debug, Clone)]
pub(crate) enum ArrR {
    Const(usize),
    /// `store(a, i, v)`; a real index or element is floored.
    Store(Box<ArrR>, Box<TermR>, Box<TermR>),
    Ite(Box<FormulaR>, Box<ArrR>, Box<ArrR>),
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
    ArrEq(ArrR, ArrR),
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
    quantifiers: bool,
) -> impl Strategy<Value = FormulaR> {
    // Without quantifiers, the quantifier arms generate negations instead.
    let quantify = move |q: fn(TypFo, Box<FormulaR>) -> FormulaR| {
        move |(t, f): (TypFo, FormulaR)| {
            if quantifiers {
                q(t, Box::new(f))
            } else {
                FormulaR::Not(Box::new(f))
            }
        }
    };
    let leaf = prop_oneof![
        1 => Just(FormulaR::True),
        1 => Just(FormulaR::False),
        1 => (0..NSYMS).prop_map(FormulaR::Prop),
        1 => var_choice().prop_map(FormulaR::Var),
        4 => atom,
    ];
    leaf.prop_recursive(depth, size, 3, move |inner| {
        prop_oneof![
            inner.clone().prop_map(|f| FormulaR::Not(Box::new(f))),
            prop::collection::vec(inner.clone(), arity()).prop_map(FormulaR::And),
            prop::collection::vec(inner.clone(), arity()).prop_map(FormulaR::Or),
            (binder_typ(), inner.clone()).prop_map(quantify(FormulaR::Exists)),
            (binder_typ(), inner.clone()).prop_map(quantify(FormulaR::Forall)),
            (inner.clone(), inner.clone(), inner).prop_map(|(c, t, e)| FormulaR::Ite(
                Box::new(c),
                Box::new(t),
                Box::new(e)
            )),
        ]
    })
}

pub(crate) fn term() -> impl Strategy<Value = TermR> {
    term_with(true, false)
}

/// Quantifier-free terms (no quantifiers in `ite` conditions).
pub(crate) fn qf_term() -> impl Strategy<Value = TermR> {
    term_with(false, false)
}

/// Terms with every construct, but (if `linear`) only linear arithmetic:
/// products scale by a literal, and divisors are literals (zero included).
fn term_with(quantifiers: bool, linear: bool) -> impl Strategy<Value = TermR> {
    let leaf = prop_oneof![
        (0..NSYMS).prop_map(TermR::IntConst),
        (0..NSYMS).prop_map(TermR::RealConst),
        (-3_i64..=3, 1_i64..=3).prop_map(|(n, d)| TermR::Lit(n, d)),
        var_choice().prop_map(TermR::Var),
    ];
    leaf.prop_recursive(3, 24, 3, move |inner| {
        // `ite` conditions: half comparisons, the usual case, and half small
        // formulas over the inner terms.
        let atom = (cmp(), inner.clone(), inner.clone())
            .prop_map(|(c, a, b)| FormulaR::Cmp(c, a, b))
            .boxed();
        let cond = prop_oneof![atom.clone(), formula_over(atom, 2, 6, quantifiers)];
        let bin = |inner: &BoxedStrategy<TermR>| (inner.clone(), inner.clone());
        // Divisors: integer literals (zero included), as in linear
        // arithmetic, and (unless `linear`) as often arbitrary terms.
        let literal = (-3_i64..=3).prop_map(|k| TermR::Lit(k, 1));
        let divisor = if linear {
            literal.boxed()
        } else {
            prop_oneof![literal, inner.clone()].boxed()
        };
        let by = |inner: &BoxedStrategy<TermR>| (inner.clone(), divisor.clone());
        let product = if linear {
            ((-3_i64..=3, 1_i64..=3), inner.clone())
                .prop_map(|((n, d), a)| TermR::Mul(vec![TermR::Lit(n, d), a]))
                .boxed()
        } else {
            prop::collection::vec(inner.clone(), arity())
                .prop_map(TermR::Mul)
                .boxed()
        };
        prop_oneof![
            prop::collection::vec(inner.clone(), arity()).prop_map(TermR::Add),
            product,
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
            (cond.clone(), bin(&inner)).prop_map(|(c, (t, e))| TermR::Ite(
                Box::new(c),
                Box::new(t),
                Box::new(e)
            )),
            (array_over(inner.clone(), cond), inner.clone())
                .prop_map(|(a, i)| TermR::Select(Box::new(a), Box::new(i))),
        ]
    })
}

/// Array terms over the array constants, with indices and elements from
/// `term` and `ite` conditions from `cond`.
fn array_over(
    term: BoxedStrategy<TermR>,
    cond: impl Strategy<Value = FormulaR> + Clone + 'static,
) -> BoxedStrategy<ArrR> {
    (0..NSYMS)
        .prop_map(ArrR::Const)
        .prop_recursive(2, 6, 2, move |inner| {
            prop_oneof![
                (inner.clone(), term.clone(), term.clone()).prop_map(|(a, i, v)| ArrR::Store(
                    Box::new(a),
                    Box::new(i),
                    Box::new(v)
                )),
                (cond.clone(), inner.clone(), inner).prop_map(|(c, a, b)| ArrR::Ite(
                    Box::new(c),
                    Box::new(a),
                    Box::new(b)
                )),
            ]
        })
        .boxed()
}

/// Comparisons of `term`s, and (less often) equalities of arrays over them.
fn atom_over(term: BoxedStrategy<TermR>) -> impl Strategy<Value = FormulaR> {
    let cmp_atom = (cmp(), term.clone(), term.clone())
        .prop_map(|(c, a, b)| FormulaR::Cmp(c, a, b))
        .boxed();
    let array = array_over(term, cmp_atom.clone());
    prop_oneof![
        4 => cmp_atom,
        1 => (array.clone(), array).prop_map(|(a, b)| FormulaR::ArrEq(a, b)),
    ]
}

pub(crate) fn formula() -> impl Strategy<Value = FormulaR> {
    formula_over(atom_over(term().boxed()), 4, 32, true)
}

/// Quantifier-free formulas, including inside their terms.
pub(crate) fn qf_formula() -> impl Strategy<Value = FormulaR> {
    formula_over(atom_over(qf_term().boxed()), 4, 32, false)
}

/// Formulas with every construct [`formula`] has (with quantifiers only if
/// `quantifiers`), but linear arithmetic only (see [`term_with`]): what
/// solvers decide without search blowing up, so tests that ask a solver to
/// decide generated formulas do not hang. (Nonlinear arithmetic is
/// undecidable, and a solver's step on it can take unbounded time, past
/// any time limit.)
#[cfg(any(feature = "z3", feature = "cvc5"))]
pub(crate) fn lira_formula(quantifiers: bool) -> impl Strategy<Value = FormulaR> {
    formula_over(
        atom_over(term_with(quantifiers, true).boxed()),
        4,
        32,
        quantifiers,
    )
}

/// Linear terms: symbols, literals and (if `vars`) variables, combined by
/// sums, negation, scaling by a literal and division by a nonzero integer
/// literal.
pub(crate) fn linear_term(vars: bool) -> impl Strategy<Value = TermR> {
    let lit = || (-3_i64..=3, 1_i64..=3).prop_map(|(n, d)| TermR::Lit(n, d));
    let leaf = prop_oneof![
        2 => (0..NSYMS).prop_map(TermR::IntConst),
        2 => (0..NSYMS).prop_map(TermR::RealConst),
        1 => lit(),
        if vars { 3 } else { 0 } => var_choice().prop_map(TermR::Var),
    ];
    leaf.prop_recursive(3, 16, 4, move |inner| {
        let divisor = prop_oneof![-3_i64..=-1, 1_i64..=3].prop_map(|k| TermR::Lit(k, 1));
        prop_oneof![
            prop::collection::vec(inner.clone(), 0..=4).prop_map(TermR::Add),
            inner.clone().prop_map(|a| TermR::Neg(Box::new(a))),
            (lit(), inner.clone()).prop_map(|(k, a)| TermR::Mul(vec![k, a])),
            (inner, divisor).prop_map(|(a, k)| TermR::Div(Box::new(a), Box::new(k))),
        ]
    })
}

/// Formulas over linear atoms ([`linear_term`]); with `quantifiers`, also
/// quantifiers, whose variables the atoms use.
pub(crate) fn linear_formula(quantifiers: bool) -> impl Strategy<Value = FormulaR> {
    formula_over(linear_atom(quantifiers), 4, 24, quantifiers)
}

/// A comparison of two [`linear_term`]s.
pub(crate) fn linear_atom(vars: bool) -> impl Strategy<Value = FormulaR> {
    (cmp(), linear_term(vars), linear_term(vars)).prop_map(|(c, a, b)| FormulaR::Cmp(c, a, b))
}

/// Linear terms mixing integers and reals ([`linear_term`]'s, over `Int`
/// and `Real` symbols and variables), with `floor`, and `idiv` and `mod` by
/// a nonzero literal (of the floor of a real operand) in floor or
/// Euclidean rounding.
pub(crate) fn mixed_term(vars: bool) -> impl Strategy<Value = TermR> {
    let lit = || (-3_i64..=3, 1_i64..=3).prop_map(|(n, d)| TermR::Lit(n, d));
    let leaf = prop_oneof![
        2 => (0..NSYMS).prop_map(TermR::IntConst),
        2 => (0..NSYMS).prop_map(TermR::RealConst),
        1 => lit(),
        if vars { 3 } else { 0 } => var_choice().prop_map(TermR::Var),
    ];
    leaf.prop_recursive(3, 16, 4, move |inner| {
        let divisor = || prop_oneof![-3_i64..=-1, 1_i64..=3].prop_map(|k| TermR::Lit(k, 1));
        let roundings = || prop_oneof![Just(Rounding::Floor), Just(Rounding::Euclid)];
        prop_oneof![
            2 => prop::collection::vec(inner.clone(), 0..=4).prop_map(TermR::Add),
            1 => inner.clone().prop_map(|a| TermR::Neg(Box::new(a))),
            2 => (lit(), inner.clone()).prop_map(|(k, a)| TermR::Mul(vec![k, a])),
            1 => (inner.clone(), divisor()).prop_map(|(a, k)| TermR::Div(Box::new(a), Box::new(k))),
            2 => inner.clone().prop_map(|a| TermR::Floor(Box::new(a))),
            1 => (inner.clone(), divisor(), roundings())
                .prop_map(|(a, k, r)| TermR::IDiv(Box::new(a), Box::new(k), r)),
            1 => (inner, divisor(), roundings())
                .prop_map(|(a, k, r)| TermR::Mod(Box::new(a), Box::new(k), r)),
        ]
    })
}

/// A comparison of two [`mixed_term`]s.
pub(crate) fn mixed_atom(vars: bool) -> impl Strategy<Value = FormulaR> {
    (cmp(), mixed_term(vars), mixed_term(vars)).prop_map(|(c, a, b)| FormulaR::Cmp(c, a, b))
}

/// Formulas over [`mixed_atom`]s; with `quantifiers`, also quantifiers,
/// whose variables the atoms use.
pub(crate) fn mixed_formula(quantifiers: bool) -> impl Strategy<Value = FormulaR> {
    formula_over(mixed_atom(quantifiers), 3, 16, quantifiers)
}

/// Linear integer terms: `Int` symbols, integer literals and (if `vars`)
/// `Int` variables, combined by sums, negation, scaling by a literal, and
/// `floor` of division, `idiv` and `mod` by a nonzero literal, in every
/// rounding mode (truncation, which builds an `ite`, only if `truncate`).
pub(crate) fn presburger_term(vars: bool, truncate: bool) -> impl Strategy<Value = TermR> {
    let leaf = prop_oneof![
        3 => (0..NSYMS).prop_map(TermR::IntConst),
        1 => (-3_i64..=3).prop_map(|n| TermR::Lit(n, 1)),
        if vars { 3 } else { 0 } => var_choice().prop_map(TermR::IntVar),
    ];
    let roundings = if truncate {
        rounding().boxed()
    } else {
        prop_oneof![Just(Rounding::Floor), Just(Rounding::Euclid)].boxed()
    };
    leaf.prop_recursive(3, 16, 4, move |inner| {
        let lit = || (-3_i64..=3).prop_map(|k| TermR::Lit(k, 1));
        let divisor = || prop_oneof![-3_i64..=-1, 1_i64..=3].prop_map(|k| TermR::Lit(k, 1));
        let by = |inner: &BoxedStrategy<TermR>| (inner.clone(), divisor(), roundings.clone());
        prop_oneof![
            prop::collection::vec(inner.clone(), 0..=4).prop_map(TermR::Add),
            inner.clone().prop_map(|a| TermR::Neg(Box::new(a))),
            (lit(), inner.clone()).prop_map(|(k, a)| TermR::Mul(vec![k, a])),
            (inner.clone(), divisor())
                .prop_map(|(a, k)| TermR::Floor(Box::new(TermR::Div(Box::new(a), Box::new(k))))),
            by(&inner).prop_map(|(a, k, r)| TermR::IDiv(Box::new(a), Box::new(k), r)),
            by(&inner).prop_map(|(a, k, r)| TermR::Mod(Box::new(a), Box::new(k), r)),
        ]
    })
}

/// A comparison of two [`presburger_term`]s.
pub(crate) fn presburger_atom(vars: bool, truncate: bool) -> impl Strategy<Value = FormulaR> {
    (
        cmp(),
        presburger_term(vars, truncate),
        presburger_term(vars, truncate),
    )
        .prop_map(|(c, a, b)| FormulaR::Cmp(c, a, b))
}

/// Formulas over [`presburger_atom`]s; with `quantifiers`, also quantifiers,
/// whose `Int` variables the atoms use.
pub(crate) fn presburger_formula(quantifiers: bool) -> impl Strategy<Value = FormulaR> {
    formula_over(presburger_atom(quantifiers, true), 3, 16, quantifiers)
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
    /// For each array: its default element and `(index, element)` stores,
    /// later ones overriding earlier ones.
    pub arrays: Vec<(i64, Vec<(i64, i64)>)>,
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
        prop::collection::vec(
            (
                -2_i64..=2,
                prop::collection::vec((-2_i64..=2, -2_i64..=2), 0..3),
            ),
            NSYMS,
        ),
        FREE_TYPS.map(value_of).to_vec(),
    )
        .prop_map(|(ints, reals, props, arrays, free)| ModelR {
            ints,
            reals,
            props,
            arrays,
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
    pub arrays: Vec<Symbol<'id>>,
    /// The domains quantifiers range over when evaluating.
    pub domains: Domains,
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
        let arrays = (0..NSYMS)
            .map(|i| ctx.mk_symbol(&format!("a{i}"), Typ::Arr))
            .collect();
        Self {
            ctx,
            ints,
            reals,
            props,
            arrays,
            domains: Domains::Full,
            scope: Vec::new(),
        }
    }

    /// Every symbol of the fixture.
    pub(crate) fn all_symbols(&self) -> Vec<Symbol<'id>> {
        self.ints
            .iter()
            .chain(&self.reals)
            .chain(&self.props)
            .chain(&self.arrays)
            .copied()
            .collect()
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
            TermR::IntVar(k) => {
                let (i, typ) = self.pick_var(*k, |t| t == TypFo::Int);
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
            TermR::Select(a, i) => {
                let (a, i) = (self.arr_term(a), self.int_term(i));
                let t = self.ctx.mk_select(a, i);
                #[expect(clippy::expect_used, reason = "the index is Int")]
                t.expect("select at an Int index")
            }
            TermR::Ite(c, t, e) => {
                let c = self.formula(c);
                let (t, e) = (self.term(t), self.term(e));
                self.ctx.mk_arith_ite(c, t, e)
            }
        }
    }

    pub(crate) fn arr_term(&mut self, a: &ArrR) -> ArrTerm<'id> {
        match a {
            ArrR::Const(i) => match self.constant(Self::sym(&self.arrays, *i)) {
                Expr::ArrTerm(t) => t,
                e => panic!("array constant is {e:?}"),
            },
            ArrR::Store(a, i, v) => {
                let (a, i, v) = (self.arr_term(a), self.int_term(i), self.int_term(v));
                let t = self.ctx.mk_store(a, i, v);
                #[expect(clippy::expect_used, reason = "index and element are Int")]
                t.expect("store of Int index and element")
            }
            ArrR::Ite(c, a, b) => {
                let (c, a, b) = (self.formula(c), self.arr_term(a), self.arr_term(b));
                self.ctx.mk_arr_ite(c, a, b)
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
            FormulaR::ArrEq(a, b) => {
                let (a, b) = (self.arr_term(a), self.arr_term(b));
                self.ctx.mk_arr_eq(a, b)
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
            arrays: self
                .arrays
                .iter()
                .zip(&m.arrays)
                .map(|(s, (default, stores))| {
                    let points = stores
                        .iter()
                        .map(|(i, v)| (QQ::of_i64(*i), QQ::of_i64(*v)))
                        .collect();
                    (
                        *s,
                        ArrV {
                            default: QQ::of_i64(*default),
                            points,
                        },
                    )
                })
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
            ArithTermView::Select(a, i) => {
                let a = self.eval_arr(m, env, a);
                a.get(&self.eval_term(m, env, i))
            }
            v @ ArithTermView::App(..) => panic!("evaluator does not support {v:?}"),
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
                let mut values = self.domains.values(typ).into_iter();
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
            FormulaView::Atom(Atom::ArrEq(a, b)) => {
                let (a, b) = (self.eval_arr(m, env, a), self.eval_arr(m, env, b));
                a.same(&b)
            }
            v @ FormulaView::Proposition(_) => panic!("evaluator does not support {v:?}"),
        }
    }

    /// Evaluate an array term; see [`Self::eval_term`] for `env`.
    pub(crate) fn eval_arr(&self, m: &Model<'id>, env: &mut Vec<Val>, a: ArrTerm<'id>) -> ArrV {
        match self.ctx.view_arr_term(a) {
            ArrTermView::App(sym, args) if args.is_empty() => {
                match m.arrays.iter().find(|(s, _)| *s == sym) {
                    Some((_, v)) => v.clone(),
                    None => panic!("no value for array {sym:?}"),
                }
            }
            ArrTermView::Store(a, i, v) => {
                let mut a = self.eval_arr(m, env, a);
                let (i, v) = (self.eval_term(m, env, i), self.eval_term(m, env, v));
                a.points.push((i, v));
                a
            }
            ArrTermView::Ite(c, a, b) => {
                if self.eval_formula(m, env, c) {
                    self.eval_arr(m, env, a)
                } else {
                    self.eval_arr(m, env, b)
                }
            }
            v => panic!("evaluator does not support {v:?}"),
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
    pub arrays: Vec<(Symbol<'id>, ArrV)>,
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

/// An array value in the reference evaluator: a default element and a
/// list of stores, later ones overriding earlier ones. (Deliberately not
/// [`crate::interpretation::ArrayValue`], so that the two can be checked
/// against each other.)
#[derive(Debug, Clone)]
pub(crate) struct ArrV {
    pub default: QQ,
    pub points: Vec<(QQ, QQ)>,
}

impl ArrV {
    pub(crate) fn get(&self, index: &QQ) -> QQ {
        self.points
            .iter()
            .rev()
            .find(|(i, _)| i == index)
            .map_or_else(|| self.default.clone(), |(_, v)| v.clone())
    }

    /// Do the arrays agree at every index? Off the stored indices, each is
    /// its default.
    pub(crate) fn same(&self, other: &Self) -> bool {
        self.default == other.default
            && self
                .points
                .iter()
                .chain(&other.points)
                .all(|(i, _)| self.get(i) == other.get(i))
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

impl<'id> Fixture<'id> {
    /// The interpretation and variable values of a reference model.
    pub(crate) fn interpretation(
        &self,
        m: &Model<'id>,
    ) -> (
        crate::interpretation::Interpretation<'id>,
        Vec<crate::interpretation::Scalar>,
    ) {
        use crate::interpretation::{Interpretation, Scalar, Value};
        let mut interp = Interpretation::new();
        for (s, q) in &m.consts {
            if let Err(e) = interp.insert(&self.ctx, *s, Value::Real(q.clone())) {
                panic!("fixture model does not fit: {e}");
            }
        }
        for (s, b) in &m.props {
            if let Err(e) = interp.insert(&self.ctx, *s, Value::Bool(*b)) {
                panic!("fixture model does not fit: {e}");
            }
        }
        for (s, a) in &m.arrays {
            let mut value = crate::interpretation::ArrayValue::constant(a.default.floor());
            for (i, v) in &a.points {
                value.set(i.floor(), v.floor());
            }
            if let Err(e) = interp.insert(&self.ctx, *s, Value::Arr(value)) {
                panic!("fixture model does not fit: {e}");
            }
        }
        let vars = m
            .free
            .iter()
            .map(|v| match v {
                Val::Num(q) => Scalar::Real(q.clone()),
                Val::Bool(b) => Scalar::Bool(*b),
            })
            .collect();
        (interp, vars)
    }

    /// `f` with each free variable replaced by its value in `m` (variables
    /// past the values given get the first value), so that `f` is closed and
    /// means what it meant at `m`.
    pub(crate) fn at_free_values(&mut self, m: &ModelR, f: Formula<'id>) -> Formula<'id> {
        let values: Vec<Expr<'id>> = m
            .free
            .iter()
            .map(|v| match v {
                Val::Num(q) => self.ctx.mk_real(q.clone()).into(),
                Val::Bool(true) => self.ctx.mk_true().into(),
                Val::Bool(false) => self.ctx.mk_false().into(),
            })
            .collect();
        let Some(&fallback) = values.first() else {
            panic!("models give free variables values");
        };
        let at = |i: u32, _| values.get(i as usize).copied().unwrap_or(fallback);
        match super::substitute(&mut self.ctx, &at, f.into()) {
            Ok(closed) => as_formula(closed),
            Err(e) => panic!("ill-typed substitution: {e:?}"),
        }
    }

    /// Replace free variable `i` of `f` by a constant `v<i>` of its type
    /// (the same constant on every call).
    #[cfg(any(feature = "z3", feature = "cvc5"))]
    pub(crate) fn close(&mut self, f: Formula<'id>) -> Formula<'id> {
        let consts: Vec<Expr<'id>> = FREE_TYPS
            .iter()
            .enumerate()
            .map(|(i, typ)| {
                let name = format!("v{i}");
                let sym = match self.ctx.get_named_symbol(&name) {
                    Some(sym) => sym,
                    None => match self.ctx.register_named_symbol(&name, Typ::from(*typ)) {
                        Ok(sym) => sym,
                        Err(e) => panic!("fresh name: {e:?}"),
                    },
                };
                self.constant(sym)
            })
            .collect();
        // Generated formulas only have free variables below `FREE_TYPS.len()`.
        let subst = |i: u32, typ| match consts.get(i as usize) {
            Some(c) => *c,
            None => panic!("free variable {i} of type {typ:?} out of range"),
        };
        match super::substitute(&mut self.ctx, &subst, f.into()) {
            Ok(closed) => as_formula(closed),
            Err(e) => panic!("ill-typed substitution: {e:?}"),
        }
    }
}
