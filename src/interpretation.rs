//! Interpretations (models): values for symbols, and evaluation of
//! quantifier-free expressions under them.

use std::collections::BTreeMap;
use std::fmt;

use hashbrown::HashMap;

use crate::num::{Rounding, QQ, ZZ};
use crate::syntax::traverse::{try_memo_dfs, Step};
use crate::syntax::{
    is_subtype, rewrite, substitute, ArithTerm, ArrTerm, Context, Expr, ExprId, Formula, SExprNode,
    Symbol, Typ, TypFo, VarTypeError,
};

/// The value of a symbol in an interpretation.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Value<'id> {
    /// The value of an `Int` or `Real` constant.
    Real(QQ),
    /// The value of a `Bool` constant.
    Bool(bool),
    /// The value of an array constant.
    Arr(ArrayValue),
    /// The value of a function symbol: an expression in which de Bruijn
    /// variable `i` stands for argument `i`.
    Fun(Expr<'id>),
}

/// The value of a quantifier-free expression.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Scalar {
    /// The value of an `Int` or `Real` expression (integral for `Int`).
    Real(QQ),
    /// The value of a formula.
    Bool(bool),
    /// The value of an array term.
    Arr(ArrayValue),
}

/// The value of an array, a function from `Int` to `Int`: a default
/// element, and the finitely many indices where the array differs from it.
///
/// Every array value is of this form (`store(... store(const(d), i1, v1)
/// ..., in, vn)` in SMT-LIB terms), and the representation is canonical:
/// two array values are equal exactly when they agree at every index.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct ArrayValue {
    default: ZZ,
    /// Indices whose element is not `default`.
    exceptions: BTreeMap<ZZ, ZZ>,
}

impl ArrayValue {
    /// The array with element `default` at every index.
    #[must_use]
    pub fn constant(default: ZZ) -> Self {
        Self {
            default,
            exceptions: BTreeMap::new(),
        }
    }

    /// The element at every index but the exceptions.
    #[must_use]
    pub fn default_element(&self) -> &ZZ {
        &self.default
    }

    /// The element at `index`.
    #[must_use]
    pub fn get(&self, index: &ZZ) -> &ZZ {
        self.exceptions.get(index).unwrap_or(&self.default)
    }

    /// Set the element at `index` to `value`.
    pub fn set(&mut self, index: ZZ, value: ZZ) {
        if value == self.default {
            self.exceptions.remove(&index);
        } else {
            self.exceptions.insert(index, value);
        }
    }

    /// This array with the element at `index` set to `value` (SMT-LIB's
    /// `store`).
    #[must_use]
    pub fn store(mut self, index: ZZ, value: ZZ) -> Self {
        self.set(index, value);
        self
    }

    /// The indices whose element is not the default, with their elements,
    /// in index order.
    pub fn exceptions(&self) -> impl Iterator<Item = (&ZZ, &ZZ)> + '_ {
        self.exceptions.iter()
    }
}

/// [`Interpretation::insert`] was given a value that does not fit the
/// symbol's type.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ValueError {
    /// The value's kind (number, Boolean, array or function) does not
    /// match the symbol's type, or a function body's type is not a subtype
    /// of the result type.
    Type {
        /// The symbol given the value.
        symbol: String,
        /// The symbol's type.
        expected: Typ,
    },
    /// A non-integral value for an `Int` symbol.
    NotIntegral {
        /// The symbol given the value.
        symbol: String,
    },
    /// A function body uses a variable that is not a parameter, or at a type
    /// its parameter does not provide.
    Parameter {
        /// The function symbol given the body.
        symbol: String,
        /// The offending variable.
        index: u32,
    },
    /// A function body applies a function symbol. (Bodies may only mention
    /// constants, so that unfolding them always terminates.)
    NestedApplication {
        /// The function symbol given the body.
        symbol: String,
    },
}

impl fmt::Display for ValueError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Type { symbol, expected } => {
                write!(f, "value of the wrong type for symbol {symbol} of type {expected:?}")
            }
            Self::NotIntegral { symbol } => {
                write!(f, "non-integral value for integer symbol {symbol}")
            }
            Self::Parameter { symbol, index } => write!(
                f,
                "body of function {symbol} uses variable {index}, which is not a parameter of a suitable type"
            ),
            Self::NestedApplication { symbol } => {
                write!(f, "body of function {symbol} applies a function symbol")
            }
        }
    }
}

impl std::error::Error for ValueError {}

/// Evaluation needs something the interpretation or environment does not
/// provide.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum EvalError {
    /// A symbol whose value is needed has none (and the interpretation is
    /// not complete).
    Unbound {
        /// The symbol without a value.
        symbol: String,
    },
    /// A free variable whose value is needed is past the end of the
    /// environment, or its value does not fit its type (a number for a
    /// `Bool` variable, a Boolean for a numeric one, or a non-integer for an
    /// `Int` one).
    Var {
        /// The variable's de Bruijn index.
        index: u32,
    },
    /// The expression has a quantifier.
    Quantifier,
}

impl fmt::Display for EvalError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Unbound { symbol } => write!(f, "no value for symbol {symbol}"),
            Self::Var { index } => write!(f, "no value of the right kind for variable {index}"),
            Self::Quantifier => write!(f, "cannot evaluate a quantifier"),
        }
    }
}

impl std::error::Error for EvalError {}

/// An interpretation: values for symbols, plus the values of division and
/// remainder by zero.
///
/// As in SMT-LIB, `a / 0` and `mod(a, 0)` are unspecified, but they are
/// functions of `a`: an interpretation fixes them. By default `a / 0 = 0`
/// and `mod(a, 0) = a` (which keeps `a = b * idiv(a, b) + mod(a, b)`, with
/// `idiv(a, 0) = floor(a / 0) = 0`); see [`Interpretation::set_div_by_zero`].
///
/// An interpretation is *partial* or *complete*. In a partial one, a
/// symbol without a value has none, and evaluation that needs it fails
/// with [`EvalError::Unbound`]. In a complete one, every symbol without a
/// value has the default of its type: 0 for `Int` and `Real`, `false` for
/// `Bool`, and for a function symbol the constant function with the
/// default of its result type; an array's default is 0 at every index. Models
/// from a [`Solver`](crate::smt::Solver) are complete, as SMT-LIB model
/// completion asks.
///
/// Evaluation is lazy in `ite` and short-circuits `&&`/`||` errors: a
/// missing value is only an error if the result depends on it.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct Interpretation<'id> {
    values: BTreeMap<Symbol<'id>, Value<'id>>,
    /// Whether symbols without values have their type's default.
    complete: bool,
    /// `a / 0` as a term in variable 0 (`a`), if not the default 0.
    div_by_zero: Option<ArithTerm<'id>>,
    /// `mod(a, 0)` as a term in variable 0 (`a`), if not the default `a`.
    mod_by_zero: Option<ArithTerm<'id>>,
}

impl<'id> Interpretation<'id> {
    /// The empty partial interpretation, with the default division by
    /// zero.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// The empty complete interpretation, with the default division by
    /// zero: every symbol has its type's default until given a value.
    #[must_use]
    pub fn new_complete() -> Self {
        Self {
            complete: true,
            ..Self::default()
        }
    }

    /// Is this interpretation complete (do symbols without values have
    /// their type's default)?
    #[must_use]
    pub fn is_complete(&self) -> bool {
        self.complete
    }

    /// Make this interpretation complete or partial, keeping its values.
    pub fn set_complete(&mut self, complete: bool) {
        self.complete = complete;
    }

    /// Give `symbol` the value `value`, returning its previous value.
    ///
    /// The value must fit the symbol's type: a number for `Int` and `Real`
    /// (integral for `Int`), a Boolean for `Bool`, and for a function symbol
    /// a body of a subtype of its result type whose free variables are
    /// parameters, each used at a supertype of the parameter's type. A body
    /// may not apply function symbols. An array symbol takes an array
    /// value.
    ///
    /// # Errors
    ///
    /// Returns a [`ValueError`] if `value` does not fit `symbol`'s type, as
    /// above; the interpretation is then unchanged.
    pub fn insert(
        &mut self,
        ctx: &Context<'id>,
        symbol: Symbol<'id>,
        value: Value<'id>,
    ) -> Result<Option<Value<'id>>, ValueError> {
        check_value(ctx, symbol, &value)?;
        Ok(self.values.insert(symbol, value))
    }

    /// The value `symbol` was given, if any. (Defaults of a complete
    /// interpretation are not included; see [`Interpretation::constant`].)
    #[must_use]
    pub fn get(&self, symbol: Symbol<'id>) -> Option<&Value<'id>> {
        self.values.get(&symbol)
    }

    /// The value of the constant `symbol` (an `Int`, `Real`, `Bool` or
    /// array symbol): the value it was given, or its type's default if this
    /// interpretation is complete. `None` if it has no value, or is a
    /// function symbol.
    #[must_use]
    pub fn constant(&self, ctx: &Context<'id>, symbol: Symbol<'id>) -> Option<Scalar> {
        match (self.values.get(&symbol), ctx.typ_symbol(symbol)) {
            (Some(Value::Real(q)), _) => Some(Scalar::Real(q.clone())),
            (Some(Value::Bool(b)), _) => Some(Scalar::Bool(*b)),
            (Some(Value::Arr(a)), _) => Some(Scalar::Arr(a.clone())),
            (None, Typ::Int | Typ::Real | Typ::Bool | Typ::Arr) if self.complete => {
                default_of(ctx.typ_symbol(symbol))
            }
            _ => None,
        }
    }

    /// The default value of `symbol`'s result if it has no value and this
    /// interpretation is complete.
    fn default_result(&self, ctx: &Context<'id>, symbol: Symbol<'id>) -> Option<Scalar> {
        if self.complete && !self.values.contains_key(&symbol) {
            default_of(ctx.typ_symbol(symbol))
        } else {
            None
        }
    }

    /// The symbols with values, and their values, in symbol order.
    pub fn iter(&self) -> impl Iterator<Item = (Symbol<'id>, &Value<'id>)> + '_ {
        self.values.iter().map(|(s, v)| (*s, v))
    }

    /// Set the values of division and remainder by zero, as functions of
    /// the dividend `a`, given as terms in which variable 0 stands for `a`:
    /// `a / 0` is `div`, a term in a `Real` variable, and `mod(a, 0)` is
    /// `modulo`, an `Int` term in an `Int` variable (`mod` only applies to
    /// integers). `None` restores the default for that operation.
    ///
    /// # Errors
    ///
    /// Returns a [`ValueError`] if a term does not fit, as for function
    /// bodies (see [`Interpretation::insert`]): it may only use variable 0
    /// (at a supertype of its type), and may not apply function symbols.
    /// The interpretation is then unchanged.
    pub fn set_div_by_zero(
        &mut self,
        ctx: &Context<'id>,
        div: Option<ArithTerm<'id>>,
        modulo: Option<ArithTerm<'id>>,
    ) -> Result<(), ValueError> {
        if let Some(d) = div {
            check_body(ctx, "/", &[TypFo::Real], TypFo::Real, d.into())?;
        }
        if let Some(m) = modulo {
            check_body(ctx, "mod", &[TypFo::Int], TypFo::Int, m.into())?;
        }
        self.div_by_zero = div;
        self.mod_by_zero = modulo;
        Ok(())
    }

    /// Evaluate an arithmetic term. Free variable `i` takes the value
    /// `vars[i]`.
    ///
    /// # Errors
    ///
    /// Returns an [`EvalError`] if the value depends on a symbol without a
    /// value ([`EvalError::Unbound`]), on a variable `vars` gives no value
    /// of its type ([`EvalError::Var`]), or on a quantifier
    /// ([`EvalError::Quantifier`]).
    pub fn evaluate_term(
        &self,
        ctx: &Context<'id>,
        vars: &[Scalar],
        term: ArithTerm<'id>,
    ) -> Result<QQ, EvalError> {
        match self.evaluate(ctx, vars, Expr::from(term).id())? {
            Scalar::Real(q) => Ok(q),
            _ => ill_sorted(),
        }
    }

    /// Evaluate a formula. Free variable `i` takes the value `vars[i]`.
    ///
    /// # Errors
    ///
    /// Returns an [`EvalError`] if the value depends on a symbol without a
    /// value ([`EvalError::Unbound`]), on a variable `vars` gives no value
    /// of its type ([`EvalError::Var`]), or on a quantifier
    /// ([`EvalError::Quantifier`]).
    pub fn evaluate_formula(
        &self,
        ctx: &Context<'id>,
        vars: &[Scalar],
        formula: Formula<'id>,
    ) -> Result<bool, EvalError> {
        match self.evaluate(ctx, vars, Expr::from(formula).id())? {
            Scalar::Bool(b) => Ok(b),
            _ => ill_sorted(),
        }
    }

    /// Evaluate an array term. Free variable `i` takes the value `vars[i]`.
    ///
    /// # Errors
    ///
    /// Returns an [`EvalError`] if the value depends on a symbol without a
    /// value ([`EvalError::Unbound`]), on a variable `vars` gives no value
    /// of its type ([`EvalError::Var`]), or on a quantifier
    /// ([`EvalError::Quantifier`]).
    pub fn evaluate_array(
        &self,
        ctx: &Context<'id>,
        vars: &[Scalar],
        term: ArrTerm<'id>,
    ) -> Result<ArrayValue, EvalError> {
        match self.evaluate(ctx, vars, Expr::from(term).id())? {
            Scalar::Arr(a) => Ok(a),
            _ => ill_sorted(),
        }
    }

    fn evaluate(
        &self,
        ctx: &Context<'id>,
        vars: &[Scalar],
        id: ExprId,
    ) -> Result<Scalar, EvalError> {
        Evaluator::new(self, ctx, vars).value(id)
    }

    /// Replace every symbol that has a value by that value: constants by
    /// literals, and applications of function symbols by their bodies, with
    /// the arguments substituted for the parameters. In a complete
    /// interpretation, symbols without values are replaced by their
    /// defaults; otherwise they are kept.
    ///
    /// Array values have no syntax, so array symbols are kept; but a select
    /// or array equality whose value is determined (no variables, and every
    /// array it mentions has a value) is replaced by that value.
    pub fn substitute(&self, ctx: &mut Context<'id>, expr: Expr<'id>) -> Expr<'id> {
        let up = |ctx: &mut Context<'id>, e: Expr<'id>| -> Expr<'id> {
            if matches!(
                ctx.node(e.id()),
                SExprNode::Select(..) | SExprNode::ArrEq(..)
            ) {
                return match self.evaluate(ctx, &[], e.id()) {
                    Ok(Scalar::Real(q)) => ctx.mk_real(q).into(),
                    Ok(Scalar::Bool(true)) => ctx.mk_true().into(),
                    Ok(Scalar::Bool(false)) => ctx.mk_false().into(),
                    _ => e,
                };
            }
            let Some((symbol, args)) = application(ctx, e) else {
                return e;
            };
            match self.default_result(ctx, symbol) {
                Some(Scalar::Real(q)) => return ctx.mk_real(q).into(),
                Some(Scalar::Bool(true)) => return ctx.mk_true().into(),
                Some(Scalar::Bool(false)) => return ctx.mk_false().into(),
                Some(Scalar::Arr(_)) | None => {}
            }
            match (self.values.get(&symbol), args.as_slice()) {
                (Some(Value::Real(q)), []) => ctx.mk_real(q.clone()).into(),
                (Some(Value::Bool(true)), []) => ctx.mk_true().into(),
                (Some(Value::Bool(false)), []) => ctx.mk_false().into(),
                (Some(Value::Fun(body)), _) => {
                    let fallback = e;
                    let unfolded = substitute(
                        ctx,
                        &|i, _| args.get(i as usize).copied().unwrap_or(fallback),
                        *body,
                    );
                    // `insert` checked that parameters are used at
                    // supertypes of their types, so this succeeds.
                    unfolded.unwrap_or(e)
                }
                _ => e,
            }
        };
        // Values fit their symbols' types (checked by `insert`), so the
        // rewrite cannot fail.
        rewrite(ctx, None, Some(&up), expr).unwrap_or(expr)
    }

    /// Select an implicant of `formula` that holds here: a list of literals
    /// (atoms and negated atoms) that are true in this interpretation and
    /// whose conjunction implies `formula`. `None` if `formula` is false
    /// here.
    ///
    /// Terms in the literals have no `ite`: each is replaced by the branch
    /// this interpretation selects, and the literals then also imply its
    /// condition (or its negation). Boolean arguments of function
    /// applications are likewise replaced by `true` or `false`. Free
    /// variable `i` takes the value `vars[i]`.
    ///
    /// # Errors
    ///
    /// Returns an [`EvalError`], as
    /// [`Interpretation::evaluate_formula`] does, if a part of `formula`
    /// the implicant is drawn from cannot be evaluated: it needs a symbol
    /// without a value, a variable `vars` gives no value of its type, or
    /// a quantifier is reached.
    pub fn select_implicant(
        &self,
        ctx: &mut Context<'id>,
        vars: &[Scalar],
        formula: Formula<'id>,
    ) -> Result<Option<Vec<Formula<'id>>>, EvalError> {
        let root = Expr::from(formula).id();
        let mut state = Implicant {
            values: HashMap::new(),
            interp: self,
            vars,
            ctx,
        };
        let selected = try_memo_dfs(
            &mut state,
            (root, Role::Holds(true)),
            |state, &(id, role)| state.expand(id, role),
            |state, plan, children| Ok(state.combine(plan, children)),
        )?;
        Ok(selected.map(|s| {
            s.literals
                .into_iter()
                .map(|id| match ctx.id_to_expr_pub(id) {
                    Expr::Formula(f) => f,
                    // Unreachable: literals are formulas.
                    _ => formula,
                })
                .collect()
        }))
    }
}

/// Evaluation found a number where a Boolean belongs, or vice versa.
/// Expressions are well-sorted by construction, and variables are checked
/// against their types, so this cannot happen.
#[expect(
    clippy::panic,
    reason = "unreachable: expressions are well-sorted by construction"
)]
fn ill_sorted<T>() -> T {
    panic!("ill-sorted expression")
}

/// The default value of a constant of type `typ`, or of the result of a
/// function of type `typ`.
fn default_of(typ: &Typ) -> Option<Scalar> {
    let result = match typ {
        Typ::Fun(_, result) => *result,
        Typ::Int => TypFo::Int,
        Typ::Real => TypFo::Real,
        Typ::Bool => TypFo::Bool,
        Typ::Arr => TypFo::Arr,
    };
    Some(match result {
        TypFo::Int | TypFo::Real => Scalar::Real(QQ::zero()),
        TypFo::Bool => Scalar::Bool(false),
        TypFo::Arr => Scalar::Arr(ArrayValue::constant(ZZ::zero())),
    })
}

/// `e`'s symbol and arguments, if it is an application (or constant).
fn application<'id>(ctx: &Context<'id>, e: Expr<'id>) -> Option<(Symbol<'id>, Vec<Expr<'id>>)> {
    match ctx.node(e.id()) {
        SExprNode::App(symbol, args) => Some((
            *symbol,
            args.iter().map(|a| ctx.id_to_expr_pub(*a)).collect(),
        )),
        _ => None,
    }
}

fn check_value<'id>(
    ctx: &Context<'id>,
    symbol: Symbol<'id>,
    value: &Value<'id>,
) -> Result<(), ValueError> {
    let name = || ctx.show_symbol(symbol).to_string();
    let typ = ctx.typ_symbol(symbol);
    let type_error = || ValueError::Type {
        symbol: name(),
        expected: typ.clone(),
    };
    match (typ, value) {
        (Typ::Int, Value::Real(q)) if !q.is_integer() => {
            Err(ValueError::NotIntegral { symbol: name() })
        }
        (Typ::Int | Typ::Real, Value::Real(_))
        | (Typ::Bool, Value::Bool(_))
        | (Typ::Arr, Value::Arr(_)) => Ok(()),
        (Typ::Fun(params, result), Value::Fun(body)) => {
            check_body(ctx, ctx.show_symbol(symbol), params, *result, *body)
        }
        _ => Err(type_error()),
    }
}

/// Check that `body` can be the body of a function `symbol` with
/// parameters `params` and result type `result`.
fn check_body<'id>(
    ctx: &Context<'id>,
    symbol: &str,
    params: &[TypFo],
    result: TypFo,
    body: Expr<'id>,
) -> Result<(), ValueError> {
    let symbol = || symbol.to_string();
    if !is_subtype(ctx.expr_typ(body), result) {
        return Err(ValueError::Type {
            symbol: symbol(),
            expected: Typ::Fun(params.to_vec(), result),
        });
    }
    // A variable used at two types cannot match its parameter's type.
    let free = ctx.free_vars(body).map_err(|e| ValueError::Parameter {
        symbol: symbol(),
        index: match e {
            VarTypeError::Conflict { index, .. } => index,
            VarTypeError::Binder { .. } => 0,
        },
    })?;
    for (index, used) in free {
        match params.get(index as usize) {
            Some(param) if is_subtype(*param, used) => {}
            _ => {
                return Err(ValueError::Parameter {
                    symbol: symbol(),
                    index,
                })
            }
        }
    }
    if ctx
        .symbols(body)
        .iter()
        .any(|s| matches!(ctx.typ_symbol(*s), Typ::Fun(..)))
    {
        return Err(ValueError::NestedApplication { symbol: symbol() });
    }
    Ok(())
}

// ---------------------------------------------------------------------------
// Evaluation
// ---------------------------------------------------------------------------

/// Evaluation of the nodes of one expression under fixed variables.
struct Evaluator<'a, 'id> {
    interp: &'a Interpretation<'id>,
    ctx: &'a Context<'id>,
    vars: &'a [Scalar],
    memo: HashMap<ExprId, Result<Scalar, EvalError>>,
}

impl<'a, 'id> Evaluator<'a, 'id> {
    fn new(interp: &'a Interpretation<'id>, ctx: &'a Context<'id>, vars: &'a [Scalar]) -> Self {
        Self {
            interp,
            ctx,
            vars,
            memo: HashMap::new(),
        }
    }

    /// The value of `root`. Every node's value is memoised, so later calls
    /// on shared subexpressions are cheap.
    fn value(&mut self, root: ExprId) -> Result<Scalar, EvalError> {
        if let Some(v) = self.memo.get(&root) {
            return v.clone();
        }
        // Errors are values here, not failures: `ite`, `&&` and `||` may not
        // depend on a child that fails.
        let Ok(v) = try_memo_dfs::<_, _, _, _, std::convert::Infallible>(
            self,
            root,
            |ev, &id| {
                Ok(match ev.memo.get(&id) {
                    Some(v) => Step::Done(v.clone()),
                    None => match ev.ctx.node(id) {
                        SExprNode::Exists(..) | SExprNode::Forall(..) => {
                            Step::Done(Err(EvalError::Quantifier))
                        }
                        node => {
                            let mut children = Vec::new();
                            node.for_each_child(|c| children.push(c));
                            Step::Children(children, (id, node.clone()))
                        }
                    },
                })
            },
            |ev, (id, node), values| {
                let v = ev.combine(&node, &values);
                ev.memo.insert(id, v.clone());
                Ok(v)
            },
        );
        self.memo.insert(root, v.clone());
        v
    }

    fn combine(
        &self,
        node: &SExprNode<'id>,
        values: &[Result<Scalar, EvalError>],
    ) -> Result<Scalar, EvalError> {
        let real = |v: &Result<Scalar, EvalError>| -> Result<QQ, EvalError> {
            match v {
                Ok(Scalar::Real(q)) => Ok(q.clone()),
                Ok(_) => ill_sorted(),
                Err(e) => Err(e.clone()),
            }
        };
        let array = |v: &Result<Scalar, EvalError>| -> Result<ArrayValue, EvalError> {
            match v {
                Ok(Scalar::Arr(a)) => Ok(a.clone()),
                Ok(_) => ill_sorted(),
                Err(e) => Err(e.clone()),
            }
        };
        // Indices and elements are `Int`s.
        let integer = |v: &Result<Scalar, EvalError>| real(v).map(|q| q.floor());
        let boolean = |v: &Result<Scalar, EvalError>| -> Result<bool, EvalError> {
            match v {
                Ok(Scalar::Bool(b)) => Ok(*b),
                Ok(_) => ill_sorted(),
                Err(e) => Err(e.clone()),
            }
        };
        let reals = || values.iter().map(real).collect::<Result<Vec<QQ>, _>>();
        // Nodes have the number of children their kind requires.
        let pair = || -> Result<(QQ, QQ), EvalError> {
            match values {
                [a, b] => Ok((real(a)?, real(b)?)),
                _ => ill_sorted(),
            }
        };
        let first = || values.first().map_or_else(ill_sorted, real);
        use Scalar::{Arr, Bool, Real};
        Ok(match node {
            SExprNode::Real(q) => Real(q.clone()),
            SExprNode::True => Bool(true),
            SExprNode::False => Bool(false),
            SExprNode::Var(i, typ) => self.var(*i, *typ)?,
            SExprNode::App(symbol, _) => self.apply(*symbol, values)?,
            SExprNode::Add(_) => Real(reals()?.into_iter().fold(QQ::zero(), |a, b| a + b)),
            SExprNode::Mul(_) => Real(reals()?.into_iter().fold(QQ::one(), |a, b| a * b)),
            SExprNode::Neg(_) => Real(-first()?),
            SExprNode::Floor(_) => Real(QQ::of_zz(&first()?.floor())),
            SExprNode::Div(..) => {
                let (a, b) = pair()?;
                match a.checked_div(&b) {
                    Some(q) => Real(q),
                    None => self.by_zero(self.interp.div_by_zero, a, QQ::zero)?,
                }
            }
            SExprNode::Mod(..) => {
                let (a, b) = pair()?;
                match a.checked_modulo(&b, Rounding::Euclid) {
                    Some(r) => Real(r),
                    None => {
                        let a2 = a.clone();
                        self.by_zero(self.interp.mod_by_zero, a, || a2)?
                    }
                }
            }
            SExprNode::Eq(..) => {
                let (a, b) = pair()?;
                Bool(a == b)
            }
            SExprNode::Leq(..) => {
                let (a, b) = pair()?;
                Bool(a <= b)
            }
            SExprNode::Lt(..) => {
                let (a, b) = pair()?;
                Bool(a < b)
            }
            SExprNode::Not(_) => Bool(!values.first().map_or_else(ill_sorted, boolean)?),
            // A false conjunct decides `&&` even if another fails.
            SExprNode::And(_) => {
                let bs: Vec<_> = values.iter().map(boolean).collect();
                if bs.iter().any(|b| matches!(b, Ok(false))) {
                    Bool(false)
                } else {
                    Bool(
                        bs.into_iter()
                            .collect::<Result<Vec<_>, _>>()?
                            .into_iter()
                            .all(|b| b),
                    )
                }
            }
            SExprNode::Or(_) => {
                let bs: Vec<_> = values.iter().map(boolean).collect();
                if bs.iter().any(|b| matches!(b, Ok(true))) {
                    Bool(true)
                } else {
                    Bool(
                        bs.into_iter()
                            .collect::<Result<Vec<_>, _>>()?
                            .into_iter()
                            .any(|b| b),
                    )
                }
            }
            SExprNode::Ite(..) => match values {
                [c, t, e] => {
                    if boolean(c)? {
                        t.clone()?
                    } else {
                        e.clone()?
                    }
                }
                _ => ill_sorted(),
            },
            SExprNode::Select(..) => match values {
                [a, i] => Real(QQ::of_zz(array(a)?.get(&integer(i)?))),
                _ => ill_sorted(),
            },
            SExprNode::Store(..) => match values {
                [a, i, v] => Arr(array(a)?.store(integer(i)?, integer(v)?)),
                _ => ill_sorted(),
            },
            SExprNode::ArrEq(..) => match values {
                [a, b] => Bool(array(a)? == array(b)?),
                _ => ill_sorted(),
            },
            SExprNode::Exists(..) | SExprNode::Forall(..) => return Err(EvalError::Quantifier),
        })
    }

    /// The value of variable `index`, which must be of the kind `typ`
    /// requires.
    fn var(&self, index: u32, typ: TypFo) -> Result<Scalar, EvalError> {
        match (self.vars.get(index as usize), typ) {
            (Some(v @ Scalar::Bool(_)), TypFo::Bool) | (Some(v @ Scalar::Arr(_)), TypFo::Arr) => {
                Ok(v.clone())
            }
            (Some(Scalar::Real(q)), TypFo::Real) => Ok(Scalar::Real(q.clone())),
            (Some(Scalar::Real(q)), TypFo::Int) if q.is_integer() => Ok(Scalar::Real(q.clone())),
            _ => Err(EvalError::Var { index }),
        }
    }

    /// The value of `symbol` applied to arguments with values `args`.
    fn apply(
        &self,
        symbol: Symbol<'id>,
        args: &[Result<Scalar, EvalError>],
    ) -> Result<Scalar, EvalError> {
        let unbound = || EvalError::Unbound {
            symbol: self.ctx.show_symbol(symbol).to_string(),
        };
        let Some(value) = self.interp.values.get(&symbol) else {
            return self
                .interp
                .default_result(self.ctx, symbol)
                .ok_or_else(unbound);
        };
        match value {
            Value::Real(q) => Ok(Scalar::Real(q.clone())),
            Value::Bool(b) => Ok(Scalar::Bool(*b)),
            Value::Arr(a) => Ok(Scalar::Arr(a.clone())),
            Value::Fun(body) => {
                let args: Vec<Scalar> = args.iter().cloned().collect::<Result<_, _>>()?;
                // Bodies apply no function symbols (checked by `insert`), so
                // this recursion is one level deep.
                Evaluator::new(self.interp, self.ctx, &args).value(body.id())
            }
        }
    }

    /// The value of a division or remainder of `a` by zero: `body` at `a`,
    /// or `default` if there is no body.
    fn by_zero(
        &self,
        body: Option<ArithTerm<'id>>,
        a: QQ,
        default: impl FnOnce() -> QQ,
    ) -> Result<Scalar, EvalError> {
        match body {
            None => Ok(Scalar::Real(default())),
            Some(body) => Evaluator::new(self.interp, self.ctx, &[Scalar::Real(a)])
                .value(Expr::from(body).id()),
        }
    }
}

// ---------------------------------------------------------------------------
// Implicants
// ---------------------------------------------------------------------------

/// What [`Interpretation::select_implicant`] computes for a node.
#[derive(Clone, Copy, PartialEq, Eq, Hash)]
enum Role {
    /// A formula: literals that imply it has this truth value.
    Holds(bool),
    /// An arithmetic or array term: the term with `ite`s resolved, and
    /// literals that imply it equals the original.
    Term,
}

/// The result for a node: the resolved term (for [`Role::Term`]) and the
/// literals. `None` if a formula does not have the required truth value.
#[derive(Clone)]
struct Selected {
    term: ExprId,
    literals: Vec<ExprId>,
}

enum Plan<'id> {
    /// Concatenate the children's literals; the result's term is this node.
    All(ExprId),
    /// Concatenate the children's literals; the last child is a term, whose
    /// resolved form is the result.
    Branch,
    /// Rebuild `node` from the children's resolved terms (formula children,
    /// such as function arguments, are replaced by their truth values), and
    /// concatenate their literals.
    Rebuild(SExprNode<'id>, Vec<Option<bool>>),
    /// Rebuild the atom `node` as for [`Plan::Rebuild`] and add it (or, if
    /// it is false, its negation) as a literal.
    Atom(SExprNode<'id>, Vec<Option<bool>>, bool),
}

struct Implicant<'a, 'b, 'id> {
    interp: &'a Interpretation<'id>,
    vars: &'a [Scalar],
    ctx: &'b mut Context<'id>,
    /// Values of the nodes visited, computed by one shared evaluator.
    values: HashMap<ExprId, Result<Scalar, EvalError>>,
}

impl<'id> Implicant<'_, '_, 'id> {
    fn eval(&mut self, id: ExprId) -> Result<Scalar, EvalError> {
        if let Some(v) = self.values.get(&id) {
            return v.clone();
        }
        let mut ev = Evaluator::new(self.interp, self.ctx, self.vars);
        ev.memo = std::mem::take(&mut self.values);
        let v = ev.value(id);
        self.values = ev.memo;
        v
    }

    fn truth(&mut self, id: ExprId) -> Result<bool, EvalError> {
        match self.eval(id)? {
            Scalar::Bool(b) => Ok(b),
            _ => ill_sorted(),
        }
    }

    fn is_formula(&self, id: ExprId) -> bool {
        matches!(self.ctx.id_to_expr_pub(id), Expr::Formula(_))
    }

    #[expect(clippy::type_complexity, reason = "one step of try_memo_dfs")]
    fn expand(
        &mut self,
        id: ExprId,
        role: Role,
    ) -> Result<Step<(ExprId, Role), Option<Selected>, Plan<'id>>, EvalError> {
        let done = |literals: Vec<ExprId>| Step::Done(Some(Selected { term: id, literals }));
        let node = self.ctx.node(id).clone();
        let Role::Holds(want) = role else {
            // An arithmetic or array term.
            return Ok(match node {
                SExprNode::Real(_) | SExprNode::Var(..) => done(Vec::new()),
                SExprNode::App(_, ref args) if args.is_empty() => done(Vec::new()),
                SExprNode::Ite(c, t, e) => {
                    let cond_value = self.truth(c)?;
                    let branch = if cond_value { t } else { e };
                    Step::Children(
                        vec![(c, Role::Holds(cond_value)), (branch, Role::Term)],
                        Plan::Branch,
                    )
                }
                node => self.rebuild_children(node, |plan| plan)?,
            });
        };
        // A formula, which must evaluate to `want`.
        if self.truth(id)? != want {
            return Ok(Step::Done(None));
        }
        Ok(match node {
            SExprNode::True | SExprNode::False => done(Vec::new()),
            SExprNode::And(fs) if want => {
                Step::Children(fs.iter().map(|f| (*f, role)).collect(), Plan::All(id))
            }
            SExprNode::Or(fs) if !want => {
                Step::Children(fs.iter().map(|f| (*f, role)).collect(), Plan::All(id))
            }
            // One disjunct (or conjunct) with the required value suffices.
            SExprNode::And(fs) | SExprNode::Or(fs) => {
                let mut chosen = None;
                for f in fs {
                    if self.truth(f)? == want {
                        chosen = Some(f);
                        break;
                    }
                }
                match chosen {
                    Some(f) => Step::Children(vec![(f, role)], Plan::All(id)),
                    // Unreachable: the node has value `want`.
                    None => Step::Done(None),
                }
            }
            SExprNode::Not(f) => Step::Children(vec![(f, Role::Holds(!want))], Plan::All(id)),
            SExprNode::Ite(c, t, e) => {
                let cond_value = self.truth(c)?;
                let branch = if cond_value { t } else { e };
                Step::Children(
                    vec![(c, Role::Holds(cond_value)), (branch, role)],
                    Plan::All(id),
                )
            }
            SExprNode::Exists(..) | SExprNode::Forall(..) => return Err(EvalError::Quantifier),
            // Atoms and propositions.
            node @ (SExprNode::Eq(..)
            | SExprNode::ArrEq(..)
            | SExprNode::Leq(..)
            | SExprNode::Lt(..)
            | SExprNode::App(..)
            | SExprNode::Var(..)) => self.rebuild_children(node, |plan| match plan {
                Plan::Rebuild(node, truths) => Plan::Atom(node, truths, want),
                plan => plan,
            })?,
            // Unreachable: the remaining nodes are not formulas.
            _ => done(Vec::new()),
        })
    }

    /// Resolve the children of `node`: arithmetic and array children as
    /// terms, and formula children (arguments of applications) by their
    /// values.
    #[expect(clippy::type_complexity, reason = "one step of try_memo_dfs")]
    fn rebuild_children(
        &mut self,
        node: SExprNode<'id>,
        plan: impl FnOnce(Plan<'id>) -> Plan<'id>,
    ) -> Result<Step<(ExprId, Role), Option<Selected>, Plan<'id>>, EvalError> {
        let mut ids = Vec::new();
        node.for_each_child(|c| ids.push(c));
        let mut children = Vec::new();
        let mut truths = Vec::new();
        for c in ids {
            if self.is_formula(c) {
                let b = self.truth(c)?;
                children.push((c, Role::Holds(b)));
                truths.push(Some(b));
            } else {
                children.push((c, Role::Term));
                truths.push(None);
            }
        }
        Ok(Step::Children(children, plan(Plan::Rebuild(node, truths))))
    }

    fn combine(&mut self, plan: Plan<'id>, children: Vec<Option<Selected>>) -> Option<Selected> {
        let children: Vec<Selected> = children.into_iter().collect::<Option<_>>()?;
        let literals = || {
            children
                .iter()
                .flat_map(|s| s.literals.iter().copied())
                .collect::<Vec<_>>()
        };
        match plan {
            Plan::All(id) => Some(Selected {
                term: id,
                literals: literals(),
            }),
            Plan::Branch => Some(Selected {
                term: children.last()?.term,
                literals: literals(),
            }),
            Plan::Rebuild(node, truths) => {
                let term = self.rebuild(node, &children, &truths);
                Some(Selected {
                    term,
                    literals: literals(),
                })
            }
            Plan::Atom(node, truths, want) => {
                let atom = self.rebuild(node, &children, &truths);
                let literal = if want { atom } else { self.negate(atom) };
                let mut literals = literals();
                literals.push(literal);
                Some(Selected {
                    term: atom,
                    literals,
                })
            }
        }
    }

    /// `node` with each child replaced by its resolved term, or by `true` or
    /// `false` where `truths` gives a formula child's value.
    fn rebuild(
        &mut self,
        node: SExprNode<'id>,
        children: &[Selected],
        truths: &[Option<bool>],
    ) -> ExprId {
        let mut i = 0;
        let ctx = &mut *self.ctx;
        let mut new_children = Vec::new();
        for (k, s) in children.iter().enumerate() {
            new_children.push(match truths.get(k).copied().flatten() {
                Some(true) => ctx.intern_node(SExprNode::True),
                Some(false) => ctx.intern_node(SExprNode::False),
                None => s.term,
            });
        }
        let node = node.map_children(|old| {
            let new = new_children.get(i).copied().unwrap_or(old);
            i += 1;
            new
        });
        ctx.intern_node(node)
    }

    /// A literal equivalent to the negation of the false atom `atom`.
    fn negate(&mut self, atom: ExprId) -> ExprId {
        let node = self.ctx.node(atom).clone();
        let new = match node {
            SExprNode::Leq(a, b) => SExprNode::Lt(b, a),
            SExprNode::Lt(a, b) => SExprNode::Leq(b, a),
            // `a != b`: whichever of `a < b` and `b < a` holds.
            SExprNode::Eq(a, b) => {
                let less = matches!(
                    (self.eval(a), self.eval(b)),
                    (Ok(Scalar::Real(x)), Ok(Scalar::Real(y))) if x < y
                );
                if less {
                    SExprNode::Lt(a, b)
                } else {
                    SExprNode::Lt(b, a)
                }
            }
            _ => SExprNode::Not(atom),
        };
        self.ctx.intern_node(new)
    }
}

#[cfg(test)]
mod tests {
    use proptest::prelude::*;

    use super::*;
    use crate::num::testing::qq;
    use crate::syntax::testing::{
        arith, as_formula, formula, model, qf_formula, qf_term, with_fixture, ArrV,
    };
    use crate::syntax::{Atom, FormulaView};

    /// Is `f` a literal: an atom, or the negation of a proposition?
    fn is_literal<'id>(ctx: &Context<'id>, f: Formula<'id>) -> bool {
        match ctx.view_formula(f) {
            FormulaView::Atom(_) | FormulaView::Proposition(_) => true,
            FormulaView::Not(g) => matches!(
                ctx.view_formula(g),
                FormulaView::Proposition(_) | FormulaView::Atom(Atom::ArrEq(..))
            ),
            _ => false,
        }
    }

    /// Does `e` contain an `ite`?
    fn has_ite(ctx: &Context<'_>, e: Expr<'_>) -> bool {
        let mut found = false;
        crate::syntax::traverse::visit(ctx, e.id(), |id| {
            found |= matches!(ctx.node(id), SExprNode::Ite(..));
        });
        found
    }

    proptest! {
        /// On quantifier-free formulas, evaluation agrees with the reference
        /// evaluator (whose division by zero is the default).
        #[test]
        fn evaluation_matches_reference(phi in qf_formula(), t in qf_term(), m in model()) {
            with_fixture(|fx| {
                let (phi, t) = (fx.formula(&phi), fx.term(&t));
                let m = fx.model(&m);
                let (interp, vars) = fx.interpretation(&m);
                prop_assert_eq!(interp.evaluate_formula(&fx.ctx, &vars, phi), Ok(fx.holds(&m, phi)));
                prop_assert_eq!(interp.evaluate_term(&fx.ctx, &vars, t), Ok(fx.value(&m, t)));
                Ok(())
            })?;
        }

        /// Evaluation is correct wherever it succeeds, and fails only for a
        /// reason the formula gives: a quantifier, or a symbol without a
        /// value. Here one symbol is left out of the interpretation.
        #[test]
        fn evaluation_fails_only_for_a_reason(phi in formula(), m in model(), missing in any::<prop::sample::Index>()) {
            with_fixture(|fx| {
                let phi = fx.formula(&phi);
                let m = fx.model(&m);
                let (mut interp, vars) = fx.interpretation(&m);
                let syms: Vec<Symbol<'_>> = fx.all_symbols();
                let missing = *missing.get(&syms);
                interp.values.remove(&missing);
                match interp.evaluate_formula(&fx.ctx, &vars, phi) {
                    Ok(b) => prop_assert_eq!(b, fx.holds(&m, phi)),
                    Err(EvalError::Quantifier) => {
                        let mut quantified = false;
                        crate::syntax::traverse::visit(&fx.ctx, phi.id, |id| quantified |= fx.ctx.node(id).is_binder());
                        prop_assert!(quantified);
                    }
                    Err(EvalError::Unbound { symbol }) => {
                        prop_assert_eq!(symbol.as_str(), fx.ctx.show_symbol(missing));
                        prop_assert!(fx.ctx.symbols(phi).contains(&missing));
                    }
                    Err(e) => prop_assert!(false, "unexpected error {e}"),
                }
                Ok(())
            })?;
        }

        /// In a complete interpretation, a symbol without a value has its
        /// type's default: evaluation never reports it unbound, and both
        /// evaluation and substitution agree with the reference model in
        /// which the symbol has the default.
        #[test]
        fn completion_gives_defaults(phi in formula(), m in model(), missing in any::<prop::sample::Index>()) {
            with_fixture(|fx| {
                let phi = fx.formula(&phi);
                let mut m = fx.model(&m);
                let (mut interp, vars) = fx.interpretation(&m);
                let syms: Vec<Symbol<'_>> = fx.all_symbols();
                let missing = *missing.get(&syms);
                interp.values.remove(&missing);
                interp.set_complete(true);
                if *fx.ctx.typ_symbol(missing) == Typ::Bool {
                    prop_assert_eq!(interp.constant(&fx.ctx, missing), Some(Scalar::Bool(false)));
                    m.props.retain(|(s, _)| *s != missing);
                    m.props.push((missing, false));
                } else if *fx.ctx.typ_symbol(missing) == Typ::Arr {
                    let zeros = ArrayValue::constant(ZZ::zero());
                    prop_assert_eq!(interp.constant(&fx.ctx, missing), Some(Scalar::Arr(zeros)));
                    let zeros = ArrV { default: QQ::zero(), points: Vec::new() };
                    m.arrays.retain(|(s, _)| *s != missing);
                    m.arrays.push((missing, zeros));
                } else {
                    prop_assert_eq!(interp.constant(&fx.ctx, missing), Some(Scalar::Real(QQ::zero())));
                    m.set_const(missing, QQ::zero());
                }
                match interp.evaluate_formula(&fx.ctx, &vars, phi) {
                    Ok(b) => prop_assert_eq!(b, fx.holds(&m, phi)),
                    Err(EvalError::Quantifier) => {}
                    Err(e) => prop_assert!(false, "unexpected error {e}"),
                }
                let ground = as_formula(interp.substitute(&mut fx.ctx, phi.into()));
                prop_assert!(fx.ctx.symbols(ground).iter().all(|s| fx.arrays.contains(s)));
                prop_assert_eq!(fx.holds(&m, ground), fx.holds(&m, phi));
                Ok(())
            })?;
        }

        /// Array values are canonical: two are equal exactly when they agree
        /// at every index (as the reference evaluator decides), and `get`
        /// gives the last element stored at an index.
        #[test]
        fn array_values_are_extensional(
            a in (-2_i64..=2, prop::collection::vec((-2_i64..=2, -2_i64..=2), 0..5)),
            b in (-2_i64..=2, prop::collection::vec((-2_i64..=2, -2_i64..=2), 0..5)),
        ) {
            let build = |(d, stores): &(i64, Vec<(i64, i64)>)| {
                let value = stores.iter().fold(ArrayValue::constant(ZZ::from(*d)), |v, (i, x)| {
                    v.store(ZZ::from(*i), ZZ::from(*x))
                });
                let reference = ArrV {
                    default: QQ::of_i64(*d),
                    points: stores.iter().map(|(i, x)| (QQ::of_i64(*i), QQ::of_i64(*x))).collect(),
                };
                (value, reference)
            };
            let ((va, ra), (vb, rb)) = (build(&a), build(&b));
            prop_assert_eq!(va == vb, ra.same(&rb));
            for i in -3..=3 {
                prop_assert_eq!(QQ::of_zz(va.get(&ZZ::from(i))), ra.get(&QQ::of_i64(i)));
            }
            prop_assert!(va.exceptions().all(|(_, x)| x != va.default_element()));
        }

        /// Substituting a full interpretation removes every symbol but
        /// arrays (which have no literals) and preserves meaning,
        /// quantifiers included.
        #[test]
        fn substitute_preserves_meaning(phi in formula(), m in model()) {
            with_fixture(|fx| {
                let phi = fx.formula(&phi);
                let m = fx.model(&m);
                let (interp, _) = fx.interpretation(&m);
                let ground = as_formula(interp.substitute(&mut fx.ctx, phi.into()));
                prop_assert!(fx.ctx.symbols(ground).iter().all(|s| fx.arrays.contains(s)));
                prop_assert_eq!(fx.holds(&m, ground), fx.holds(&m, phi));
                Ok(())
            })?;
        }

        /// `select_implicant` gives a list of `ite`-free literals that hold
        /// here and imply the formula (checked against other models), and
        /// `None` exactly when the formula is false here.
        #[test]
        fn implicants_hold_and_imply(
            phi in qf_formula(),
            m in model(),
            others in prop::collection::vec(model(), 8),
        ) {
            with_fixture(|fx| {
                let phi = fx.formula(&phi);
                let m = fx.model(&m);
                let (interp, vars) = fx.interpretation(&m);
                let implicant = interp.select_implicant(&mut fx.ctx, &vars, phi)?;
                prop_assert_eq!(implicant.is_some(), fx.holds(&m, phi));
                let Some(literals) = implicant else { return Ok(()) };
                for l in &literals {
                    prop_assert!(is_literal(&fx.ctx, *l));
                    prop_assert!(!has_ite(&fx.ctx, (*l).into()));
                    prop_assert!(fx.holds(&m, *l));
                }
                for other in &others {
                    let other = fx.model(other);
                    if literals.iter().all(|l| fx.holds(&other, *l)) {
                        prop_assert!(fx.holds(&other, phi));
                    }
                }
                Ok(())
            })?;
        }

        /// `insert` accepts a number for a numeric symbol exactly when it
        /// fits (integral for `Int`), and rejects kinds that do not fit.
        #[test]
        fn insert_checks_constants(q in qq(), b in any::<bool>()) {
            with_fixture(|fx| {
                let (Some(&i), Some(&r), Some(&p)) = (fx.ints.first(), fx.reals.first(), fx.props.first()) else {
                    return Err(TestCaseError::fail("fixture has too few symbols"));
                };
                let mut interp = Interpretation::new();
                let ctx = &fx.ctx;
                prop_assert_eq!(interp.insert(ctx, i, Value::Real(q.clone())).is_ok(), q.is_integer());
                prop_assert!(interp.insert(ctx, r, Value::Real(q.clone())).is_ok());
                prop_assert!(interp.insert(ctx, p, Value::Bool(b)).is_ok());
                prop_assert!(interp.insert(ctx, p, Value::Real(q.clone())).is_err());
                prop_assert!(interp.insert(ctx, r, Value::Bool(b)).is_err());
                Ok(())
            })?;
        }

        /// A function's value is its body with the arguments' values for its
        /// parameters, both when evaluated and when substituted.
        #[test]
        fn functions_apply_their_bodies(a in qf_term(), b in qf_term(), m in model()) {
            with_fixture(|fx| {
                // f(x: Int, y: Real) = 2 * x + y
                let f = fx.ctx.mk_symbol("f", Typ::Fun(vec![TypFo::Int, TypFo::Real], TypFo::Real));
                let x = arith(fx.ctx.mk_var(0, TypFo::Int));
                let y = arith(fx.ctx.mk_var(1, TypFo::Real));
                let two = fx.ctx.mk_int(2);
                let twice_x = fx.ctx.mk_mul(&[two, x]);
                let body = fx.ctx.mk_add(&[twice_x, y]);
                let m = fx.model(&m);
                let (mut interp, vars) = fx.interpretation(&m);
                interp.insert(&fx.ctx, f, Value::Fun(body.into()))?;

                let a = fx.int_term(&a);
                let b = fx.term(&b);
                let app = arith(fx.ctx.mk_app(f, &[a.into(), b.into()])?);
                let expected = QQ::of_i64(2) * fx.value(&m, a) + fx.value(&m, b);
                prop_assert_eq!(interp.evaluate_term(&fx.ctx, &vars, app), Ok(expected.clone()));
                let unfolded = arith(interp.substitute(&mut fx.ctx, app.into()));
                prop_assert_eq!(fx.value(&m, unfolded), expected);
                Ok(())
            })?;
        }

        /// Division and remainder by zero follow `set_div_by_zero`.
        #[test]
        fn division_by_zero_is_configurable(a in qf_term(), m in model()) {
            with_fixture(|fx| {
                // a / 0 = a + 1 and mod(a, 0) = 2 * a.
                let v_real = arith(fx.ctx.mk_var(0, TypFo::Real));
                let v_int = arith(fx.ctx.mk_var(0, TypFo::Int));
                let (one, two) = (fx.ctx.mk_one(), fx.ctx.mk_int(2));
                let div = fx.ctx.mk_add(&[v_real, one]);
                let modulo = fx.ctx.mk_mul(&[two, v_int]);
                let m = fx.model(&m);
                let (mut interp, vars) = fx.interpretation(&m);
                interp.set_div_by_zero(&fx.ctx, Some(div), Some(modulo))?;

                let zero = fx.ctx.mk_zero();
                let real_a = fx.term(&a);
                let int_a = fx.int_term(&a);
                let quotient = fx.ctx.mk_div(real_a, zero);
                let remainder = fx.ctx.mk_mod(int_a, zero, Rounding::Euclid)?;
                // The dividend may itself divide by zero, so its value is
                // taken from `interp` too.
                let va = interp.evaluate_term(&fx.ctx, &vars, real_a)?;
                let vi = interp.evaluate_term(&fx.ctx, &vars, int_a)?;
                prop_assert_eq!(interp.evaluate_term(&fx.ctx, &vars, quotient), Ok(va + QQ::one()));
                prop_assert_eq!(interp.evaluate_term(&fx.ctx, &vars, remainder), Ok(QQ::of_i64(2) * vi));
                Ok(())
            })?;
        }
    }

    /// Function bodies must use parameters at types they provide, have a
    /// subtype of the result type, and apply no function symbols.
    /// Completion gives function symbols the constant function with their
    /// result type's default, in evaluation and in substitution; a partial
    /// interpretation reports them unbound.
    #[test]
    fn completion_of_functions() -> Result<(), TestCaseError> {
        with_fixture(|fx| {
            let ctx = &mut fx.ctx;
            let f = ctx.mk_symbol("f", Typ::Fun(vec![TypFo::Real], TypFo::Real));
            let p = ctx.mk_symbol("p", Typ::Fun(vec![TypFo::Int], TypFo::Bool));
            let one = ctx.mk_one();
            let f1 = arith(ctx.mk_app(f, &[one.into()])?);
            let f1_plus_1 = ctx.mk_add(&[f1, one]);
            let p1 = as_formula(ctx.mk_app(p, &[one.into()])?);
            let partial = Interpretation::new();
            let r = partial.evaluate_term(ctx, &[], f1_plus_1);
            prop_assert!(matches!(r, Err(EvalError::Unbound { .. })), "{r:?}");
            prop_assert_eq!(partial.constant(ctx, f), None);
            let complete = Interpretation::new_complete();
            prop_assert_eq!(complete.evaluate_term(ctx, &[], f1_plus_1), Ok(QQ::one()));
            prop_assert_eq!(complete.evaluate_formula(ctx, &[], p1), Ok(false));
            // `constant` is for constants only.
            prop_assert_eq!(complete.constant(ctx, f), None);
            let ground = complete.substitute(ctx, f1_plus_1.into());
            prop_assert!(ctx.symbols(ground).is_empty());
            prop_assert_eq!(
                complete.evaluate_term(ctx, &[], arith(ground)),
                Ok(QQ::one())
            );
            Ok(())
        })
    }

    #[test]
    fn insert_checks_function_bodies() -> Result<(), TestCaseError> {
        with_fixture(|fx| {
            let ctx = &mut fx.ctx;
            // f: Int -> Int and g: Real -> Real.
            let f = ctx.mk_symbol("f", Typ::Fun(vec![TypFo::Int], TypFo::Int));
            let g = ctx.mk_symbol("g", Typ::Fun(vec![TypFo::Real], TypFo::Real));
            let x_int = arith(ctx.mk_var(0, TypFo::Int));
            let x_real = arith(ctx.mk_var(0, TypFo::Real));
            let y = arith(ctx.mk_var(1, TypFo::Int));
            let half = ctx.mk_real(QQ::one() / QQ::of_i64(2));
            let half_x = ctx.mk_mul(&[half, x_int]);
            let applies_g = ctx.mk_app(g, &[x_real.into()])?;
            let ctx = &fx.ctx;
            let mut interp = Interpretation::new();
            // A function symbol needs a function value.
            assert!(matches!(
                interp.insert(ctx, f, Value::Bool(true)),
                Err(ValueError::Type { .. })
            ));
            let mut insert = |s, body| interp.insert(ctx, s, Value::Fun(body));

            // An Int parameter may be used as an Int or as a Real.
            assert!(insert(f, x_int.into()).is_ok());
            assert!(insert(g, x_real.into()).is_ok());
            assert!(matches!(
                insert(f, x_real.into()),
                Err(ValueError::Type { .. })
            ));
            // A Real parameter cannot be used as an Int.
            assert!(matches!(
                insert(g, x_int.into()),
                Err(ValueError::Parameter { index: 0, .. })
            ));
            // An Int result type needs an Int body.
            assert!(matches!(
                insert(f, half_x.into()),
                Err(ValueError::Type { .. })
            ));
            // Variable 1 is not a parameter.
            assert!(matches!(
                insert(f, y.into()),
                Err(ValueError::Parameter { index: 1, .. })
            ));
            // Bodies may not apply function symbols.
            assert!(matches!(
                insert(g, applies_g),
                Err(ValueError::NestedApplication { .. })
            ));
            Ok(())
        })
    }
}
