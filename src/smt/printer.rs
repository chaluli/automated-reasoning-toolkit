//! A printer of expressions and scripts in SMT-LIB 2.6 concrete syntax, for
//! other solvers and tools to read (and [`parser`](super::parser) to read
//! back).
//!
//! ```
//! use automated_reasoning_toolkit::smt::printer::print_term;
//! use automated_reasoning_toolkit::syntax::{Context, Expr, Typ};
//!
//! let printed = Context::scope(|mut ctx| {
//!     let x = ctx.mk_symbol("x", Typ::Int);
//!     let y = ctx.mk_symbol("y", Typ::Real);
//!     let (Ok(Expr::ArithTerm(x)), Ok(Expr::ArithTerm(y))) = (ctx.mk_const(x), ctx.mk_const(y))
//!     else {
//!         unreachable!()
//!     };
//!     let sum = ctx.mk_add(&[x, y]);
//!     let phi = ctx.mk_leq(sum, x);
//!     print_term(&ctx, phi).unwrap()
//! });
//! assert_eq!(printed, "(<= (+ (to_real x) y) (to_real x))");
//! ```
//!
//! # Output
//!
//! The output is well-sorted SMT-LIB, and means what the expression means
//! (see [`smt`](super) for the semantics of division by zero, which is
//! SMT-LIB's):
//! - An `Int` term where a `Real` is expected is converted with `to_real`
//!   (an integer literal is written as a decimal instead), and `floor` is
//!   `to_int`, except that the floor of `a / k`, for `a` an `Int` and `k` a
//!   positive integer literal, is `(div a k)`.
//! - A subterm that occurs more than once is bound by a `let` and printed
//!   once, so the output is proportional to the size of the expression's
//!   DAG, not of its tree. A subterm with quantified variables is shared
//!   only within the body of the innermost quantifier around its
//!   occurrences.
//! - Consecutive quantifiers of the same kind are merged, as in
//!   `(forall ((x Int) (y Int)) ...)`.
//! - Names are printed as simple symbols where possible and quoted (`|x y|`,
//!   `|let|`) otherwise. Distinct symbols get distinct names: a symbol whose
//!   name is taken by an earlier one, or is an operator, gets a suffix
//!   (`x!1`); `|` and `\`, which cannot be quoted, become `_`. Bound
//!   variables and `let`s get names that shadow nothing.
//!
//! Only closed expressions can be printed: SMT-LIB has no free variables.

use std::borrow::Cow;
use std::collections::{HashMap, HashSet};
use std::fmt;

use super::encode::children;
use super::parser::{is_predefined, is_symbol_char, sort_name, RESERVED};
use super::script::{Command, Script};
use crate::num::QQ;
use crate::syntax::{
    ArithCmp, ArithTermView, ArrTermView, Atom, Context, Expr, FormulaView, Proposition,
    Quantifier, Symbol, Typ, TypArith, TypFo,
};

/// An error from printing.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PrintError {
    /// The expression has free variables, which SMT-LIB cannot express.
    NotClosed,
}

impl fmt::Display for PrintError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::NotClosed => write!(f, "cannot print an expression with free variables"),
        }
    }
}

impl std::error::Error for PrintError {}

/// Print a closed expression as an SMT-LIB term: see [`Printer::term`].
///
/// # Errors
///
/// Returns [`PrintError::NotClosed`] if `expr` has free variables.
pub fn print_term<'id>(
    ctx: &Context<'id>,
    expr: impl Into<Expr<'id>>,
) -> Result<String, PrintError> {
    Printer::new(ctx).term(expr)
}

/// Print a script: see [`Printer::script`].
///
/// # Errors
///
/// Returns [`PrintError::NotClosed`] if a term of the script has free
/// variables.
pub fn print_script<'id>(ctx: &Context<'id>, script: &Script<'id>) -> Result<String, PrintError> {
    Printer::new(ctx).script(script)
}

/// Prints expressions and scripts, giving each symbol the same name every
/// time.
#[derive(Debug)]
pub struct Printer<'a, 'id> {
    ctx: &'a Context<'id>,
    /// Each symbol's name, unquoted.
    names: HashMap<Symbol<'id>, String>,
    /// The names in `names`.
    taken: HashSet<String>,
}

/// `name` with the characters that cannot be quoted replaced, and
/// nonempty.
fn sanitize(name: &str) -> String {
    let s: String = name
        .chars()
        .map(|c| if c == '|' || c == '\\' { '_' } else { c })
        .collect();
    if s.is_empty() {
        "x".into()
    } else {
        s
    }
}

/// `base`, or `base!k` for the least `k` that makes it free.
fn fresh(base: &str, in_use: impl Fn(&str) -> bool) -> String {
    if !in_use(base) {
        return base.to_string();
    }
    (1_u64..)
        .map(|k| format!("{base}!{k}"))
        .find(|name| !in_use(name))
        .unwrap_or_else(|| base.to_string())
}

/// `name` (from [`sanitize`]) as an SMT-LIB symbol: quoted unless it is a
/// simple symbol that is not a reserved word.
fn quote(name: &str) -> Cow<'_, str> {
    let simple = name.chars().all(is_symbol_char)
        && name.chars().next().is_some_and(|c| !c.is_ascii_digit())
        && !RESERVED.contains(&name);
    if simple {
        Cow::Borrowed(name)
    } else {
        Cow::Owned(format!("|{name}|"))
    }
}

/// The literal `q`, as a term of sort `Real` if `real` (else `Int`, in
/// which case `q` is an integer).
fn literal(q: &QQ, real: bool) -> String {
    let a = q.abs();
    let body = if a.is_integer() {
        if real {
            format!("{a}.0")
        } else {
            format!("{a}")
        }
    } else {
        format!("(/ {}.0 {}.0)", a.numerator(), a.denominator())
    };
    if q.is_negative() {
        format!("(- {body})")
    } else {
        body
    }
}

impl<'a, 'id> Printer<'a, 'id> {
    /// A printer for expressions of `ctx`.
    pub fn new(ctx: &'a Context<'id>) -> Self {
        Self {
            ctx,
            names: HashMap::new(),
            taken: HashSet::new(),
        }
    }

    /// The name `symbol` is printed as (unquoted), choosing one if it has
    /// none yet.
    fn assign(&mut self, symbol: Symbol<'id>) -> &str {
        if !self.names.contains_key(&symbol) {
            let base = sanitize(self.ctx.show_symbol(symbol));
            let name = fresh(&base, |n| self.taken.contains(n) || is_predefined(n));
            self.taken.insert(name.clone());
            self.names.insert(symbol, name);
        }
        self.names.get(&symbol).map_or("", String::as_str)
    }

    /// `symbol` as printed, quoted if need be.
    pub fn symbol(&mut self, symbol: Symbol<'id>) -> String {
        quote(self.assign(symbol)).into_owned()
    }

    /// `(declare-const ...)` or `(declare-fun ...)` for `symbol`.
    pub fn declaration(&mut self, symbol: Symbol<'id>) -> String {
        let name = self.symbol(symbol);
        match self.ctx.typ_symbol(symbol) {
            Typ::Fun(params, result) => {
                let params: Vec<&str> = params.iter().map(|t| sort_name(*t)).collect();
                format!(
                    "(declare-fun {name} ({}) {})",
                    params.join(" "),
                    sort_name(*result)
                )
            }
            Typ::Int => format!("(declare-const {name} Int)"),
            Typ::Real => format!("(declare-const {name} Real)"),
            Typ::Bool => format!("(declare-const {name} Bool)"),
            Typ::Arr => format!("(declare-const {name} (Array Int Int))"),
        }
    }

    /// `expr` as an SMT-LIB term, which must be closed.
    ///
    /// # Errors
    ///
    /// Returns [`PrintError::NotClosed`] if `expr` has free variables.
    pub fn term(&mut self, expr: impl Into<Expr<'id>>) -> Result<String, PrintError> {
        let expr = expr.into();
        if !self.ctx.is_closed(expr) {
            return Err(PrintError::NotClosed);
        }
        for symbol in self.ctx.symbols(expr) {
            self.assign(symbol);
        }
        Writer::new(self, expr).write()
    }

    /// `script` in SMT-LIB, one command per line. A symbol used before it
    /// is declared (or after its declaration is popped) is declared just
    /// before the command that uses it.
    ///
    /// # Errors
    ///
    /// Returns [`PrintError::NotClosed`] if a term of the script has free
    /// variables.
    pub fn script(&mut self, script: &Script<'id>) -> Result<String, PrintError> {
        let mut out = String::new();
        let mut declared = Declared::default();
        for command in &script.commands {
            let line = match command {
                Command::SetLogic(logic) => format!("(set-logic {logic})"),
                Command::SetInfo(keyword, value) | Command::SetOption(keyword, value) => {
                    if keyword == ":global-declarations" {
                        declared.global = value.as_deref() == Some("true");
                    }
                    let name = if matches!(command, Command::SetInfo(..)) {
                        "set-info"
                    } else {
                        "set-option"
                    };
                    match value {
                        Some(v) => format!("({name} {keyword} {v})"),
                        None => format!("({name} {keyword})"),
                    }
                }
                Command::Declare(symbol) => {
                    if declared.contains(*symbol) {
                        continue;
                    }
                    declared.insert(*symbol);
                    self.declaration(*symbol)
                }
                Command::Assert(f) => {
                    self.declare_symbols(&mut out, &mut declared, &[(*f).into()]);
                    format!("(assert {})", self.term(*f)?)
                }
                Command::CheckSat => "(check-sat)".into(),
                Command::CheckSatAssuming(fs) => {
                    let es: Vec<Expr<'id>> = fs.iter().map(|f| (*f).into()).collect();
                    self.declare_symbols(&mut out, &mut declared, &es);
                    format!("(check-sat-assuming ({}))", self.terms(&es)?)
                }
                Command::Push(n) => {
                    declared.level += u64::from(*n);
                    format!("(push {n})")
                }
                Command::Pop(n) => {
                    declared.pop(*n);
                    format!("(pop {n})")
                }
                Command::GetModel => "(get-model)".into(),
                Command::GetValue(es) => {
                    self.declare_symbols(&mut out, &mut declared, es);
                    format!("(get-value ({}))", self.terms(es)?)
                }
                Command::Echo(text) => format!("(echo \"{}\")", text.replace('"', "\"\"")),
                Command::Reset => {
                    declared = Declared::default();
                    "(reset)".into()
                }
                Command::ResetAssertions => {
                    declared.reset_assertions();
                    "(reset-assertions)".into()
                }
                Command::Exit => "(exit)".into(),
                Command::Query(text) => text.clone(),
            };
            out.push_str(&line);
            out.push('\n');
        }
        Ok(out)
    }

    /// Each of `exprs` printed, separated by spaces.
    fn terms(&mut self, exprs: &[Expr<'id>]) -> Result<String, PrintError> {
        let terms = exprs
            .iter()
            .map(|e| self.term(*e))
            .collect::<Result<Vec<_>, _>>()?;
        Ok(terms.join(" "))
    }

    /// Declare, on lines of `out`, the symbols of `exprs` not yet declared.
    fn declare_symbols(
        &mut self,
        out: &mut String,
        declared: &mut Declared<'id>,
        exprs: &[Expr<'id>],
    ) {
        for e in exprs {
            for symbol in self.ctx.symbols(*e) {
                if !declared.contains(symbol) {
                    declared.insert(symbol);
                    out.push_str(&self.declaration(symbol));
                    out.push('\n');
                }
            }
        }
    }
}

/// The symbols declared so far in a printed script, with the assertion
/// level each was declared at.
#[derive(Debug, Default)]
struct Declared<'id> {
    at: HashMap<Symbol<'id>, u64>,
    level: u64,
    /// `:global-declarations`: declarations are not removed by `pop`.
    global: bool,
}

impl<'id> Declared<'id> {
    fn contains(&self, symbol: Symbol<'id>) -> bool {
        self.at.contains_key(&symbol)
    }

    fn insert(&mut self, symbol: Symbol<'id>) {
        let level = if self.global { 0 } else { self.level };
        self.at.insert(symbol, level);
    }

    fn pop(&mut self, n: u32) {
        self.level = self.level.saturating_sub(u64::from(n));
        let level = self.level;
        self.at.retain(|_, l| *l <= level);
    }

    fn reset_assertions(&mut self) {
        self.level = 0;
        if !self.global {
            self.at.clear();
        }
    }
}

/// An occurrence of a subexpression: the expression and the scope it
/// occurs in. Scope 0 is the whole expression, and holds every closed
/// subexpression; each other scope is the body of one occurrence of a
/// quantifier.
type Key<'id> = (Expr<'id>, usize);

/// A unit of pending output.
enum Item<'id> {
    Text(Cow<'static, str>),
    /// An occurrence of a subexpression, as a term of the given sort: its
    /// `let` name if it has one, and otherwise its structure.
    Use(Key<'id>, TypFo),
    /// The structure of a subexpression, as a term of the given sort.
    Node(Key<'id>, TypFo),
    /// The `let`s of a scope, around an occurrence of its body.
    Scope(usize, Key<'id>, TypFo),
    /// Leave the scope of the innermost quantified variable.
    Unbind,
    /// Leave the scope of a `let` name.
    Release(String),
}

fn text<'id>(s: impl Into<Cow<'static, str>>) -> Item<'id> {
    Item::Text(s.into())
}

/// Writes one term.
struct Writer<'p, 'a, 'id> {
    printer: &'p Printer<'a, 'id>,
    root: Expr<'id>,
    /// The number of occurrences of each key in its scope.
    count: HashMap<Key<'id>, usize>,
    /// The scope of the body of each quantifier key.
    body_scope: HashMap<Key<'id>, usize>,
    /// The keys bound by `let`s at the top of each scope, each after the
    /// keys it contains.
    lets: Vec<Vec<Key<'id>>>,
    let_keys: HashSet<Key<'id>>,
    /// The names of the `let`s in scope.
    let_names: HashMap<Key<'id>, String>,
    /// The quantified variables in scope, innermost last.
    env: Vec<String>,
    /// How many bindings in scope (variables and `let`s) have each name.
    in_scope: HashMap<String, usize>,
    out: String,
}

impl<'p, 'a, 'id> Writer<'p, 'a, 'id> {
    fn new(printer: &'p Printer<'a, 'id>, root: Expr<'id>) -> Self {
        let mut writer = Self {
            printer,
            root,
            count: HashMap::new(),
            body_scope: HashMap::new(),
            lets: vec![Vec::new()],
            let_keys: HashSet::new(),
            let_names: HashMap::new(),
            env: Vec::new(),
            in_scope: HashMap::new(),
            out: String::new(),
        };
        writer.analyze();
        writer
    }

    fn ctx(&self) -> &'a Context<'id> {
        self.printer.ctx
    }

    /// The key of `child`, which occurs in `scope`.
    fn key(&self, child: Expr<'id>, scope: usize) -> Key<'id> {
        if self.ctx().is_closed(child) {
            (child, 0)
        } else {
            (child, scope)
        }
    }

    /// The key of `child`, a subexpression of `parent` that is not the body
    /// of a quantifier.
    fn child(&self, parent: Key<'id>, child: impl Into<Expr<'id>>) -> Key<'id> {
        self.key(child.into(), parent.1)
    }

    /// Count the occurrences of every key, and choose the `let`s.
    fn analyze(&mut self) {
        let ctx = self.ctx();
        let root = (self.root, 0);
        self.count.insert(root, 1);
        let mut visited = HashSet::new();
        let mut finished = Vec::new();
        let mut stack = vec![(root, false)];
        while let Some((key, done)) = stack.pop() {
            if done {
                finished.push(key);
                continue;
            }
            if !visited.insert(key) {
                continue;
            }
            stack.push((key, true));
            for (child, binder) in children(ctx, key.0) {
                let scope = if binder.is_some() {
                    let lets = &mut self.lets;
                    *self.body_scope.entry(key).or_insert_with(|| {
                        lets.push(Vec::new());
                        lets.len() - 1
                    })
                } else {
                    key.1
                };
                let child = self.key(child, scope);
                *self.count.entry(child).or_default() += 1;
                if !visited.contains(&child) {
                    stack.push((child, false));
                }
            }
        }
        for key in finished {
            let shared = self.count.get(&key).is_some_and(|n| *n >= 2);
            if shared && !children(ctx, key.0).is_empty() {
                if let Some(lets) = self.lets.get_mut(key.1) {
                    lets.push(key);
                    self.let_keys.insert(key);
                }
            }
        }
    }

    fn in_use(&self, name: &str) -> bool {
        self.printer.taken.contains(name) || is_predefined(name) || self.in_scope.contains_key(name)
    }

    /// Bring a new binding named after `base` into scope, returning its
    /// name.
    fn bind(&mut self, base: &str) -> String {
        let name = fresh(&sanitize(base), |n| self.in_use(n));
        *self.in_scope.entry(name.clone()).or_default() += 1;
        name
    }

    fn release(&mut self, name: &str) {
        if let Some(n) = self.in_scope.get_mut(name) {
            *n -= 1;
            if *n == 0 {
                self.in_scope.remove(name);
            }
        }
    }

    fn write(mut self) -> Result<String, PrintError> {
        let typ = self.ctx().expr_typ(self.root);
        let mut stack = vec![Item::Scope(0, (self.root, 0), typ)];
        while let Some(item) = stack.pop() {
            let items = match item {
                Item::Text(t) => {
                    self.out.push_str(&t);
                    continue;
                }
                Item::Use(key, want) => match self.let_names.get(&key) {
                    Some(name) => {
                        let name = quote(name).into_owned();
                        if want == TypFo::Real && self.ctx().expr_typ(key.0) == TypFo::Int {
                            self.out.push_str("(to_real ");
                            self.out.push_str(&name);
                            self.out.push(')');
                        } else {
                            self.out.push_str(&name);
                        }
                        continue;
                    }
                    None => vec![Item::Node(key, want)],
                },
                Item::Node(key, want) => self.node(key, want)?,
                Item::Scope(scope, body, want) => self.scope(scope, body, want),
                Item::Unbind => {
                    if let Some(name) = self.env.pop() {
                        self.release(&name);
                    }
                    continue;
                }
                Item::Release(name) => {
                    self.release(&name);
                    continue;
                }
            };
            stack.extend(items.into_iter().rev());
        }
        Ok(self.out)
    }

    /// The `let`s of `scope` around `body`.
    fn scope(&mut self, scope: usize, body: Key<'id>, want: TypFo) -> Vec<Item<'id>> {
        let lets = self.lets.get(scope).cloned().unwrap_or_default();
        let mut items = Vec::new();
        let mut names = Vec::new();
        for key in lets {
            let name = self.bind("?s");
            self.let_names.insert(key, name.clone());
            let typ = self.ctx().expr_typ(key.0);
            items.push(text(format!("(let (({} ", quote(&name))));
            items.push(Item::Node(key, typ));
            items.push(text(")) "));
            names.push(name);
        }
        items.push(Item::Use(body, want));
        for name in names.into_iter().rev() {
            items.push(text(")"));
            items.push(Item::Release(name));
        }
        items
    }

    /// The name of variable `index`.
    fn var(&self, index: u32) -> Result<Item<'id>, PrintError> {
        usize::try_from(index)
            .ok()
            .and_then(|i| self.env.len().checked_sub(i + 1))
            .and_then(|j| self.env.get(j))
            .map(|name| text(quote(name).into_owned()))
            .ok_or(PrintError::NotClosed)
    }

    /// `(op arg...)`, each argument a term of the given sort.
    fn app(&self, op: &str, parent: Key<'id>, args: &[(Expr<'id>, TypFo)]) -> Vec<Item<'id>> {
        let mut items = vec![text(format!("({op}"))];
        for (arg, typ) in args {
            items.push(text(" "));
            items.push(Item::Use(self.child(parent, *arg), *typ));
        }
        items.push(text(")"));
        items
    }

    /// `op` applied to `args` of sort `typ`: the unit of `op` if there are
    /// none, the argument itself if there is one.
    fn nary(
        &self,
        op: &str,
        unit: &str,
        parent: Key<'id>,
        args: Vec<Expr<'id>>,
        typ: TypFo,
    ) -> Vec<Item<'id>> {
        match args.as_slice() {
            [] => vec![text(unit.to_string())],
            [arg] => vec![Item::Use(self.child(parent, *arg), typ)],
            _ => {
                let args: Vec<(Expr<'id>, TypFo)> = args.into_iter().map(|a| (a, typ)).collect();
                self.app(op, parent, &args)
            }
        }
    }

    /// A symbol applied to its arguments, each converted to its parameter's
    /// sort.
    fn symbol_app(
        &self,
        parent: Key<'id>,
        symbol: Symbol<'id>,
        args: Vec<Expr<'id>>,
    ) -> Vec<Item<'id>> {
        let name = quote(self.printer.names.get(&symbol).map_or("", String::as_str)).into_owned();
        if args.is_empty() {
            return vec![text(name)];
        }
        let params: Vec<TypFo> = match self.ctx().typ_symbol(symbol) {
            Typ::Fun(params, _) => params.clone(),
            _ => Vec::new(),
        };
        let args: Vec<(Expr<'id>, TypFo)> = args
            .into_iter()
            .zip(params.into_iter().chain(std::iter::repeat(TypFo::Real)))
            .collect();
        self.app(&name, parent, &args)
    }

    /// The structure of `key`, as a term of sort `want`.
    fn node(&mut self, key: Key<'id>, want: TypFo) -> Result<Vec<Item<'id>>, PrintError> {
        let ctx = self.ctx();
        let typ = ctx.expr_typ(key.0);
        if want == TypFo::Real && typ == TypFo::Int {
            if let Expr::ArithTerm(t) = key.0 {
                if let ArithTermView::Real(q) = ctx.view_arith_term(t) {
                    return Ok(vec![text(literal(&q, true))]);
                }
            }
            return Ok(vec![
                text("(to_real "),
                Item::Node(key, TypFo::Int),
                text(")"),
            ]);
        }
        let real = typ == TypFo::Real;
        Ok(match key.0 {
            Expr::ArithTerm(t) => match ctx.view_arith_term(t) {
                ArithTermView::Real(q) => vec![text(literal(&q, real))],
                ArithTermView::App(symbol, args) => self.symbol_app(key, symbol, args),
                ArithTermView::Var(i, _) => vec![self.var(i)?],
                ArithTermView::Add(ts) => {
                    let unit = if real { "0.0" } else { "0" };
                    self.nary(
                        "+",
                        unit,
                        key,
                        ts.into_iter().map(Expr::from).collect(),
                        typ,
                    )
                }
                ArithTermView::Mul(ts) => {
                    let unit = if real { "1.0" } else { "1" };
                    self.nary(
                        "*",
                        unit,
                        key,
                        ts.into_iter().map(Expr::from).collect(),
                        typ,
                    )
                }
                ArithTermView::Div(a, b) => self.app(
                    "/",
                    key,
                    &[(a.into(), TypFo::Real), (b.into(), TypFo::Real)],
                ),
                ArithTermView::Mod(a, b) => self.app(
                    "mod",
                    key,
                    &[(a.into(), TypFo::Int), (b.into(), TypFo::Int)],
                ),
                ArithTermView::Floor(a) => {
                    if ctx.arith_term_typ(a) == TypArith::Int {
                        vec![Item::Use(self.child(key, a), TypFo::Int)]
                    } else if let Some((n, k)) = self.int_division(key, a) {
                        // `(div n k)` is `floor(n / k)` when `k > 0`.
                        let (n, k) = (n.0, k.0);
                        self.app(
                            "div",
                            (a.into(), key.1),
                            &[(n, TypFo::Int), (k, TypFo::Int)],
                        )
                    } else {
                        self.app("to_int", key, &[(a.into(), TypFo::Real)])
                    }
                }
                ArithTermView::Neg(a) => self.app("-", key, &[(a.into(), typ)]),
                ArithTermView::Ite(c, a, b) => self.app(
                    "ite",
                    key,
                    &[(c.into(), TypFo::Bool), (a.into(), typ), (b.into(), typ)],
                ),
                ArithTermView::Select(a, i) => self.app(
                    "select",
                    key,
                    &[(a.into(), TypFo::Arr), (i.into(), TypFo::Int)],
                ),
            },
            Expr::ArrTerm(t) => match ctx.view_arr_term(t) {
                ArrTermView::App(symbol, args) => self.symbol_app(key, symbol, args),
                ArrTermView::Var(i) => vec![self.var(i)?],
                ArrTermView::Store(a, i, v) => self.app(
                    "store",
                    key,
                    &[
                        (a.into(), TypFo::Arr),
                        (i.into(), TypFo::Int),
                        (v.into(), TypFo::Int),
                    ],
                ),
                ArrTermView::Ite(c, a, b) => self.app(
                    "ite",
                    key,
                    &[
                        (c.into(), TypFo::Bool),
                        (a.into(), TypFo::Arr),
                        (b.into(), TypFo::Arr),
                    ],
                ),
            },
            Expr::Formula(f) => match ctx.view_formula(f) {
                FormulaView::True => vec![text("true")],
                FormulaView::False => vec![text("false")],
                FormulaView::And(fs) => self.nary(
                    "and",
                    "true",
                    key,
                    fs.into_iter().map(Expr::from).collect(),
                    TypFo::Bool,
                ),
                FormulaView::Or(fs) => self.nary(
                    "or",
                    "false",
                    key,
                    fs.into_iter().map(Expr::from).collect(),
                    TypFo::Bool,
                ),
                FormulaView::Not(g) => self.app("not", key, &[(g.into(), TypFo::Bool)]),
                FormulaView::Quantify(q, name, typ, body) => {
                    self.quantifier(key, q, name, typ, body.into())?
                }
                FormulaView::Atom(Atom::Arith(cmp, a, b)) => {
                    let real = ctx.arith_term_typ(a) == TypArith::Real
                        || ctx.arith_term_typ(b) == TypArith::Real;
                    let sort = if real { TypFo::Real } else { TypFo::Int };
                    let op = match cmp {
                        ArithCmp::Eq => "=",
                        ArithCmp::Leq => "<=",
                        ArithCmp::Lt => "<",
                    };
                    self.app(op, key, &[(a.into(), sort), (b.into(), sort)])
                }
                FormulaView::Atom(Atom::ArrEq(a, b)) => {
                    self.app("=", key, &[(a.into(), TypFo::Arr), (b.into(), TypFo::Arr)])
                }
                FormulaView::Proposition(Proposition::Var(i)) => vec![self.var(i)?],
                FormulaView::Proposition(Proposition::App(symbol, args)) => {
                    self.symbol_app(key, symbol, args)
                }
                FormulaView::Ite(c, a, b) => self.app(
                    "ite",
                    key,
                    &[
                        (c.into(), TypFo::Bool),
                        (a.into(), TypFo::Bool),
                        (b.into(), TypFo::Bool),
                    ],
                ),
            },
        })
    }

    /// If `t`, the argument of the floor `parent`, is `n / k` for an `Int`
    /// term `n` and a positive integer literal `k`, and is printed nowhere
    /// else (so it needs no `let`), the keys of `n` and `k`.
    fn int_division(
        &self,
        parent: Key<'id>,
        t: crate::syntax::ArithTerm<'id>,
    ) -> Option<(Key<'id>, Key<'id>)> {
        let ctx = self.ctx();
        let key = self.child(parent, t);
        if self.let_keys.contains(&key) {
            return None;
        }
        let ArithTermView::Div(n, k) = ctx.view_arith_term(t) else {
            return None;
        };
        let positive_integer = matches!(
            ctx.view_arith_term(k),
            ArithTermView::Real(q) if q.is_integer() && q.is_positive()
        );
        (positive_integer && ctx.arith_term_typ(n) == TypArith::Int)
            .then(|| (self.child(key, n), self.child(key, k)))
    }

    /// A quantifier, merged with the quantifiers of the same kind directly
    /// inside it (when no `let`s come between them).
    fn quantifier(
        &mut self,
        key: Key<'id>,
        q: Quantifier,
        name: String,
        typ: TypFo,
        body: Expr<'id>,
    ) -> Result<Vec<Item<'id>>, PrintError> {
        let ctx = self.ctx();
        let mut vars = vec![(name, typ)];
        let Some(mut scope) = self.body_scope.get(&key).copied() else {
            return Err(PrintError::NotClosed);
        };
        let mut body = self.key(body, scope);
        loop {
            let no_lets = self.lets.get(scope).is_none_or(Vec::is_empty);
            if !no_lets || self.let_keys.contains(&body) {
                break;
            }
            let Expr::Formula(f) = body.0 else { break };
            let FormulaView::Quantify(q2, name2, typ2, body2) = ctx.view_formula(f) else {
                break;
            };
            let Some(inner) = self.body_scope.get(&body).copied() else {
                break;
            };
            if q2 != q {
                break;
            }
            vars.push((name2, typ2));
            scope = inner;
            body = self.key(body2.into(), scope);
        }
        let keyword = match q {
            Quantifier::Forall => "forall",
            Quantifier::Exists => "exists",
        };
        let mut header = format!("({keyword} (");
        for (i, (name, typ)) in vars.iter().enumerate() {
            let name = self.bind(name);
            if i > 0 {
                header.push(' ');
            }
            header.push('(');
            header.push_str(&quote(&name));
            header.push(' ');
            header.push_str(sort_name(*typ));
            header.push(')');
            self.env.push(name);
        }
        header.push_str(") ");
        self.out.push_str(&header);
        let mut items = vec![Item::Scope(scope, body, TypFo::Bool)];
        items.extend(vars.iter().map(|_| Item::Unbind));
        items.push(text(")"));
        Ok(items)
    }
}
