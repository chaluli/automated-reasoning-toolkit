//! A parser for SMT-LIB 2.6 scripts and terms.
//!
//! [`parse_script`] reads a script into a [`Script`] of [`Command`]s whose
//! terms are built in a [`Context`]; a [`Parser`] does the same while
//! keeping declarations between calls, and parses single terms.
//!
//! ```
//! use automated_reasoning_toolkit::smt::parser::parse_script;
//! use automated_reasoning_toolkit::syntax::Context;
//!
//! let src = "
//!     (set-logic LIA)
//!     (declare-const x Int)
//!     (assert (let ((y (+ x 1))) (and (< 0 y) (< y 3))))
//!     (check-sat)
//! ";
//! let shown = Context::scope(|mut ctx| {
//!     let script = parse_script(&mut ctx, src).unwrap();
//!     let phi = script.assertions().next().unwrap();
//!     ctx.display(phi).to_string()
//! });
//! assert_eq!(shown, "((0 < (x + 1)) && ((x + 1) < 3))");
//! ```
//!
//! # Supported language
//!
//! The logics this crate's syntax can express: the core theory, the
//! `Ints`, `Reals` and `Reals_Ints` theories, arrays from `Int` to `Int`,
//! and uninterpreted functions over `Int`, `Real`, `Bool` and
//! `(Array Int Int)`, with quantifiers.
//!
//! - Commands: `set-logic`, `set-info`, `set-option`, `declare-const`,
//!   `declare-fun`, `define-fun`, `assert`, `check-sat`,
//!   `check-sat-assuming`, `push`, `pop`, `get-model`, `get-value`, `echo`,
//!   `reset`, `reset-assertions`, `exit`, and the other `get-` commands as
//!   [`Command::Query`]. Declarations are scoped by `push` and `pop`
//!   unless `:global-declarations` is set.
//! - Terms: numerals and decimals, `let` (parallel, as SMT-LIB specifies),
//!   `forall`, `exists`, annotations (`!`, where `:named` defines a name
//!   and other attributes are ignored), and the operators `true`, `false`,
//!   `not`, `and`, `or`, `xor`, `=>`, `=`, `distinct`, `ite`, `+`, `-`,
//!   `*`, `/`, `div`, `mod`, `abs`, `to_real`, `to_int`, `is_int`,
//!   `(_ divisible n)`, `<`, `<=`, `>`, `>=`, `select` and `store`, with
//!   their SMT-LIB arities (`=>` is right-associative; `-`, `/`, `div` and
//!   `xor` left-associative; `=` and the comparisons chainable).
//!
//! Anything else (other sorts, datatypes, recursive definitions,
//! bit-vector and string literals, `match`, `as`) is an
//! [`ErrorKind::Unsupported`] error.
//!
//! # Meaning
//!
//! The parser builds terms with their SMT-LIB meaning, with these
//! differences:
//! - `Int` is a subtype of `Real`, so an `Int` may be used wherever a
//!   `Real` is expected (as Z3 allows), and `to_real` is the identity.
//! - `let` is expanded: the bound term is shared, by hash-consing, at each
//!   use, so the result is no larger than the input.
//! - `define-fun` and `:named` define macros, expanded at each use.
//! - `(div a b)` is `(ite (= b 0) (div0 a) q)`, where `q` is `floor(a / b)`
//!   (or `ceiling` for negative `b`) and `div0` is the uninterpreted
//!   function [`Parser::division_by_zero`]; the `ite` is resolved when `b`
//!   is a literal. So, as in SMT-LIB, `(div a 0)` is an unspecified
//!   function of `a`, independent of `(/ a 0)` and `(mod a 0)`.
//! - `-` of a literal (unary, or a subtrahend), and `/` of two literals
//!   with a nonzero divisor, are folded into a literal.
//! - As in Z3, an undeclared symbol such as `-1` or `-2.5` (which SMT-LIB
//!   would reject) is a negative literal.
//!
//! Nesting depth is limited only by memory: the parser grows its stack as
//! it needs to.

mod lexer;
mod term;
#[cfg(test)]
mod tests;

use std::collections::HashMap;
use std::fmt;

use lexer::{Lexer, Spanned, Token};

use super::script::{Command, Script};
use crate::syntax::{Context, Expr, Symbol, Typ, TypFo};

pub(crate) use lexer::is_symbol_char;

/// The words SMT-LIB reserves, which are not symbols unless quoted.
pub(crate) const RESERVED: &[&str] = &[
    "!",
    "_",
    "as",
    "BINARY",
    "DECIMAL",
    "exists",
    "forall",
    "HEXADECIMAL",
    "let",
    "match",
    "NUMERAL",
    "par",
    "STRING",
];

/// The operators this parser knows.
pub(crate) const OPERATORS: &[&str] = &[
    "true",
    "false",
    "not",
    "and",
    "or",
    "xor",
    "=>",
    "=",
    "distinct",
    "ite",
    "+",
    "-",
    "*",
    "/",
    "div",
    "mod",
    "abs",
    "to_real",
    "to_int",
    "is_int",
    "divisible",
    "<",
    "<=",
    ">",
    ">=",
    "select",
    "store",
];

/// Is `name` an operator, so that a script cannot declare or define it?
/// (A reserved word can be declared, and then used, quoted: `|let|`.)
pub(crate) fn is_predefined(name: &str) -> bool {
    OPERATORS.contains(&name)
}

/// A position in the source: line and column, counting from 1 (columns
/// count characters).
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct Position {
    /// The line, from 1.
    pub line: u32,
    /// The column, from 1.
    pub column: u32,
}

impl fmt::Display for Position {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}:{}", self.line, self.column)
    }
}

/// An error in the input, and where it is.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ParseError {
    /// Where the error is: the start of the offending token or term.
    pub position: Position,
    /// What the error is.
    pub kind: ErrorKind,
}

impl fmt::Display for ParseError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}: {}", self.position, self.kind)
    }
}

impl std::error::Error for ParseError {}

/// The kinds of [`ParseError`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ErrorKind {
    /// A character that cannot start a token.
    InvalidCharacter(char),
    /// A malformed numeric literal.
    InvalidLiteral(String),
    /// A string literal without its closing `"`.
    UnterminatedString,
    /// A quoted symbol without its closing `|`.
    UnterminatedSymbol,
    /// The input ended where more was expected.
    UnexpectedEnd {
        /// What was expected.
        expected: &'static str,
    },
    /// A token other than the one expected.
    Unexpected {
        /// What was expected.
        expected: &'static str,
        /// The token found.
        found: String,
    },
    /// A command this parser does not know.
    UnknownCommand(String),
    /// A symbol that is not declared, defined or bound.
    UnknownSymbol(String),
    /// A declaration or definition of a name already in use.
    AlreadyDeclared(String),
    /// A declaration or definition of a reserved word or operator name.
    Predefined(String),
    /// An operator or function applied to the wrong number of arguments.
    Arity {
        /// The operator or function.
        operator: String,
        /// How many arguments it takes, such as `2` or `at least 1`.
        expected: String,
        /// How many it was given.
        found: usize,
    },
    /// An argument of the wrong sort.
    Sort {
        /// The operator, function or construct.
        operator: String,
        /// The argument's position, counting from 0.
        index: usize,
        /// The sorts allowed there.
        expected: String,
        /// The argument's sort.
        found: String,
    },
    /// `pop` of more levels than were pushed.
    Pop {
        /// The levels popped.
        requested: u32,
        /// The levels pushed.
        pushed: u64,
    },
    /// A construct outside the supported language (see the
    /// [module documentation](self)).
    Unsupported(String),
    /// Moving a `let`-bound term under binders would overflow a de Bruijn
    /// index.
    IndexOverflow,
}

impl fmt::Display for ErrorKind {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidCharacter(c) => write!(f, "unexpected character `{c}`"),
            Self::InvalidLiteral(s) => write!(f, "invalid literal `{s}`"),
            Self::UnterminatedString => write!(f, "unterminated string literal"),
            Self::UnterminatedSymbol => write!(f, "unterminated quoted symbol"),
            Self::UnexpectedEnd { expected } => {
                write!(f, "expected {expected}, found end of input")
            }
            Self::Unexpected { expected, found } => write!(f, "expected {expected}, found {found}"),
            Self::UnknownCommand(c) => write!(f, "unknown command `{c}`"),
            Self::UnknownSymbol(s) => write!(f, "unknown symbol `{s}`"),
            Self::AlreadyDeclared(s) => write!(f, "`{s}` is already declared"),
            Self::Predefined(s) => write!(f, "`{s}` is predefined and cannot be declared"),
            Self::Arity {
                operator,
                expected,
                found,
            } => write!(
                f,
                "`{operator}` takes {expected} argument(s) but was given {found}"
            ),
            Self::Sort {
                operator,
                index,
                expected,
                found,
            } => write!(
                f,
                "argument {index} of `{operator}` has sort {found}, expected {expected}"
            ),
            Self::Pop { requested, pushed } => {
                write!(f, "cannot pop {requested} level(s): only {pushed} pushed")
            }
            Self::Unsupported(what) => write!(f, "unsupported: {what}"),
            Self::IndexOverflow => write!(f, "de Bruijn index overflow"),
        }
    }
}

/// The SMT-LIB name of a sort.
pub(crate) fn sort_name(typ: TypFo) -> &'static str {
    match typ {
        TypFo::Int => "Int",
        TypFo::Real => "Real",
        TypFo::Bool => "Bool",
        TypFo::Arr => "(Array Int Int)",
    }
}

/// The error of [`Parser::declare`]: the name is already in use.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct NameInUse(pub String);

impl fmt::Display for NameInUse {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "`{}` is already in use", self.0)
    }
}

impl std::error::Error for NameInUse {}

/// `count` consecutive pushed assertion levels, and the names declared at
/// the innermost of them (the others are empty).
#[derive(Debug, Clone)]
struct Level {
    count: u32,
    names: Vec<String>,
}

/// What a global name stands for.
#[derive(Debug, Clone)]
enum Global<'id> {
    /// A declared symbol.
    Symbol(Symbol<'id>),
    /// A definition: parameter sorts, and a body in which de Bruijn
    /// variable `i` is parameter `params.len() - 1 - i`.
    Define { params: Vec<TypFo>, body: Expr<'id> },
}

/// Parses SMT-LIB scripts and terms, keeping the names they declare and
/// define between calls.
///
/// After an error, the declarations and definitions made before it remain.
#[derive(Debug, Default)]
pub struct Parser<'id> {
    globals: HashMap<String, Global<'id>>,
    /// The names declared by scripts at level 0, which `pop` never
    /// removes. Names given to [`Parser::declare`] are in no level and are
    /// never removed.
    base: Vec<String>,
    /// The pushed assertion levels, innermost last, run-length encoded.
    levels: Vec<Level>,
    /// The number of pushed levels: the sum of the levels' counts.
    pushed: u64,
    /// `:global-declarations`: declarations are not removed by `pop`.
    global_declarations: bool,
    /// Let-bound terms moved under binders: `(term, by)` to the result.
    shifted: HashMap<(Expr<'id>, u32), Expr<'id>>,
    /// See [`Parser::division_by_zero`].
    division_by_zero: Option<Symbol<'id>>,
}

/// Parse an SMT-LIB script, declaring its symbols in `ctx`: see
/// [`Parser::script`].
///
/// # Errors
///
/// Returns the first error in the script.
pub fn parse_script<'id>(ctx: &mut Context<'id>, src: &str) -> Result<Script<'id>, ParseError> {
    Parser::new().script(ctx, src)
}

impl<'id> Parser<'id> {
    /// A parser with nothing declared.
    pub fn new() -> Self {
        Self::default()
    }

    /// Make `name` stand for `symbol` in later input, as if declared (but
    /// not removed by `pop` or `reset`).
    ///
    /// # Errors
    ///
    /// Returns [`NameInUse`] if `name` is already declared or defined, or is
    /// an operator of the supported language. A reserved word, such as
    /// `let`, can be declared: input refers to it quoted, as `|let|`.
    pub fn declare(&mut self, name: &str, symbol: Symbol<'id>) -> Result<(), NameInUse> {
        if self.globals.contains_key(name) || is_predefined(name) {
            return Err(NameInUse(name.to_string()));
        }
        self.globals
            .insert(name.to_string(), Global::Symbol(symbol));
        Ok(())
    }

    /// The function `Int -> Int` that gives `(div a 0)` as a function of
    /// `a`, if `div` has been used with a divisor that is not a nonzero
    /// literal. It is a symbol of the context named `div0`, but not a name
    /// that input can use, and it is the same for every script and term
    /// this parser reads.
    pub fn division_by_zero(&self) -> Option<Symbol<'id>> {
        self.division_by_zero
    }

    /// [`Parser::division_by_zero`], made in `ctx` if need be.
    fn division_by_zero_in(&mut self, ctx: &mut Context<'id>) -> Symbol<'id> {
        *self
            .division_by_zero
            .get_or_insert_with(|| ctx.mk_symbol("div0", Typ::Fun(vec![TypFo::Int], TypFo::Int)))
    }

    /// The symbol that `name` was declared as, if it is a declared symbol.
    pub fn symbol(&self, name: &str) -> Option<Symbol<'id>> {
        match self.globals.get(name) {
            Some(Global::Symbol(s)) => Some(*s),
            _ => None,
        }
    }

    /// Parse a script. Each declared name gets a fresh symbol of `ctx` with
    /// that name (see [`Context::mk_symbol`]).
    ///
    /// # Errors
    ///
    /// Returns the first error in the script.
    pub fn script(&mut self, ctx: &mut Context<'id>, src: &str) -> Result<Script<'id>, ParseError> {
        let mut session = Session::new(self, ctx, src);
        let mut commands = Vec::new();
        while let Some(open) = session.next_opt()? {
            if open.token != Token::LParen {
                return Err(unexpected("a command", &open));
            }
            if let Some(c) = session.command(open.start)? {
                commands.push(c);
            }
        }
        Ok(Script { commands })
    }

    /// Parse a single term, over the names declared so far.
    ///
    /// # Errors
    ///
    /// Returns the first error in the term, or an error if anything follows
    /// it.
    pub fn term(&mut self, ctx: &mut Context<'id>, src: &str) -> Result<Expr<'id>, ParseError> {
        let mut session = Session::new(self, ctx, src);
        let term = session.term()?;
        match session.next_opt()? {
            None => Ok(term.expr),
            Some(t) => Err(unexpected("the end of input", &t)),
        }
    }

    /// Declare `name` from a script, at the current assertion level.
    fn declare_scoped(
        &mut self,
        name: String,
        global: Global<'id>,
        position: Position,
    ) -> Result<(), ParseError> {
        let error = |kind| ParseError { position, kind };
        if is_predefined(&name) {
            return Err(error(ErrorKind::Predefined(name)));
        }
        if self.globals.contains_key(&name) {
            return Err(error(ErrorKind::AlreadyDeclared(name)));
        }
        self.globals.insert(name.clone(), global);
        match self.levels.last_mut() {
            Some(level) if !self.global_declarations => level.names.push(name),
            _ => self.base.push(name),
        }
        Ok(())
    }

    /// Push `n` assertion levels.
    fn push(&mut self, n: u32) {
        if n > 0 {
            self.levels.push(Level {
                count: n,
                names: Vec::new(),
            });
            self.pushed += u64::from(n);
        }
    }

    /// Pop `n` assertion levels, removing the names declared in them.
    /// Returns `false`, changing nothing, if fewer than `n` were pushed.
    fn pop(&mut self, n: u32) -> bool {
        if u64::from(n) > self.pushed {
            return false;
        }
        self.pushed -= u64::from(n);
        let mut remaining = n;
        while remaining > 0 {
            let Some(top) = self.levels.last_mut() else {
                break;
            };
            for name in top.names.drain(..) {
                self.globals.remove(&name);
            }
            if top.count <= remaining {
                remaining -= top.count;
                self.levels.pop();
            } else {
                top.count -= remaining;
                remaining = 0;
            }
        }
        true
    }

    /// Pop every level and, unless `keep_base`, remove the names declared
    /// at level 0.
    fn clear(&mut self, keep_base: bool) {
        while self.pushed > 0 {
            self.pop(u32::try_from(self.pushed).unwrap_or(u32::MAX));
        }
        if !keep_base {
            for name in std::mem::take(&mut self.base) {
                self.globals.remove(&name);
            }
        }
    }
}

/// An error for an unexpected token.
fn unexpected(expected: &'static str, found: &Spanned) -> ParseError {
    ParseError {
        position: found.position,
        kind: ErrorKind::Unexpected {
            expected,
            found: found.token.describe(),
        },
    }
}

/// What a name bound in a term stands for.
#[derive(Debug, Clone, Copy)]
enum Local<'id> {
    /// A quantified variable, bound by the binder at this depth (counting
    /// binders from 0, outermost first).
    Var { level: u32, typ: TypFo },
    /// A `let`-bound term, built at this binder depth.
    Let { value: Expr<'id>, depth: u32 },
}

/// The state of one call of the parser on some input.
struct Session<'p, 'c, 's, 'id> {
    parser: &'p mut Parser<'id>,
    ctx: &'c mut Context<'id>,
    lexer: Lexer<'s>,
    peeked: Option<Spanned>,
    /// The byte offset just past the last token consumed.
    last_end: usize,
    /// The names bound in the term being parsed, innermost last.
    locals: HashMap<String, Vec<Local<'id>>>,
    /// The number of quantifiers around the term being parsed.
    depth: u32,
}

impl<'p, 'c, 's, 'id> Session<'p, 'c, 's, 'id> {
    fn new(parser: &'p mut Parser<'id>, ctx: &'c mut Context<'id>, src: &'s str) -> Self {
        Self {
            parser,
            ctx,
            lexer: Lexer::new(src),
            peeked: None,
            last_end: 0,
            locals: HashMap::new(),
            depth: 0,
        }
    }

    fn peek(&mut self) -> Result<Option<&Spanned>, ParseError> {
        if self.peeked.is_none() {
            self.peeked = self.lexer.next_token()?;
        }
        Ok(self.peeked.as_ref())
    }

    fn next_opt(&mut self) -> Result<Option<Spanned>, ParseError> {
        let t = match self.peeked.take() {
            Some(t) => Some(t),
            None => self.lexer.next_token()?,
        };
        if let Some(t) = &t {
            self.last_end = t.end;
        }
        Ok(t)
    }

    /// The next token, which must exist.
    fn next(&mut self, expected: &'static str) -> Result<Spanned, ParseError> {
        match self.next_opt()? {
            Some(t) => Ok(t),
            None => Err(self.end_error(expected)),
        }
    }

    fn end_error(&self, expected: &'static str) -> ParseError {
        ParseError {
            position: self.lexer.position(),
            kind: ErrorKind::UnexpectedEnd { expected },
        }
    }

    fn expect(&mut self, token: &Token, expected: &'static str) -> Result<Spanned, ParseError> {
        let t = self.next(expected)?;
        if t.token == *token {
            Ok(t)
        } else {
            Err(unexpected(expected, &t))
        }
    }

    fn lparen(&mut self) -> Result<Spanned, ParseError> {
        self.expect(&Token::LParen, "`(`")
    }

    fn rparen(&mut self) -> Result<Spanned, ParseError> {
        self.expect(&Token::RParen, "`)`")
    }

    /// Is the next token `)`? (Consumes nothing.)
    fn at_rparen(&mut self) -> Result<bool, ParseError> {
        Ok(matches!(self.peek()?, Some(t) if t.token == Token::RParen))
    }

    /// A symbol or a reserved word: its name, whether it was quoted, and
    /// its position.
    fn word(&mut self, expected: &'static str) -> Result<(String, bool, Position), ParseError> {
        let t = self.next(expected)?;
        match t.token {
            Token::Symbol { name, quoted } => Ok((name, quoted, t.position)),
            _ => Err(unexpected(expected, &t)),
        }
    }

    /// A symbol, and where it is.
    fn symbol(&mut self, expected: &'static str) -> Result<(String, Position), ParseError> {
        let t = self.next(expected)?;
        match t.token {
            // A reserved word is not a symbol unless quoted.
            Token::Symbol { name, quoted } if quoted || !RESERVED.contains(&name.as_str()) => {
                Ok((name, t.position))
            }
            _ => Err(unexpected(expected, &t)),
        }
    }

    /// A numeral that fits in a `u32`.
    fn small_numeral(&mut self, expected: &'static str) -> Result<u32, ParseError> {
        let t = self.next(expected)?;
        match &t.token {
            Token::Numeral(s) => s.parse().map_err(|_| ParseError {
                position: t.position,
                kind: ErrorKind::InvalidLiteral(s.clone()),
            }),
            _ => Err(unexpected(expected, &t)),
        }
    }

    /// Skip one s-expression, returning its source text.
    fn sexpr(&mut self) -> Result<String, ParseError> {
        let first = self.next("an s-expression")?;
        let start = first.start;
        if first.token == Token::LParen {
            let mut open = 1_usize;
            while open > 0 {
                match self.next("`)`")?.token {
                    Token::LParen => open += 1,
                    Token::RParen => open -= 1,
                    _ => {}
                }
            }
        } else if first.token == Token::RParen {
            return Err(unexpected("an s-expression", &first));
        }
        Ok(self.source_text(start))
    }

    /// The source text from byte `start` to the end of the last token.
    fn source_text(&self, start: usize) -> String {
        self.lexer
            .source()
            .get(start..self.last_end)
            .unwrap_or("")
            .to_string()
    }

    /// A sort.
    fn sort(&mut self) -> Result<TypFo, ParseError> {
        let t = self.next("a sort")?;
        let unsupported = |what: String| ParseError {
            position: t.position,
            kind: ErrorKind::Unsupported(what),
        };
        match &t.token {
            Token::Symbol { name, .. } => match name.as_str() {
                "Int" => Ok(TypFo::Int),
                "Real" => Ok(TypFo::Real),
                "Bool" => Ok(TypFo::Bool),
                _ => Err(unsupported(format!("the sort `{name}`"))),
            },
            Token::LParen => {
                let start = t.start;
                let (head, _, _) = self.word("a sort")?;
                if head == "Array" {
                    let index = self.sort()?;
                    let element = self.sort()?;
                    self.rparen()?;
                    if index == TypFo::Int && element == TypFo::Int {
                        return Ok(TypFo::Arr);
                    }
                } else {
                    while !self.at_rparen()? {
                        self.sexpr()?;
                    }
                    self.rparen()?;
                }
                Err(unsupported(format!(
                    "the sort `{}`",
                    self.source_text(start)
                )))
            }
            _ => Err(unexpected("a sort", &t)),
        }
    }

    /// The rest of a command, after its `(`, which starts at byte `start`.
    /// `None` for a definition, which has no command.
    fn command(&mut self, start: usize) -> Result<Option<Command<'id>>, ParseError> {
        let (name, position) = self.symbol("a command name")?;
        let command = match name.as_str() {
            "set-logic" => Command::SetLogic(self.symbol("a logic")?.0),
            "set-info" | "set-option" => {
                let t = self.next("a keyword")?;
                let Token::Keyword(keyword) = t.token else {
                    return Err(unexpected("a keyword", &t));
                };
                let value = if self.at_rparen()? {
                    None
                } else {
                    Some(self.sexpr()?)
                };
                if name == "set-info" {
                    Command::SetInfo(keyword, value)
                } else {
                    if keyword == ":global-declarations" {
                        self.parser.global_declarations = value.as_deref() == Some("true");
                    }
                    Command::SetOption(keyword, value)
                }
            }
            "declare-const" => {
                let (sym, position) = self.symbol("a symbol")?;
                let typ = Typ::from(self.sort()?);
                self.declare(sym, typ, position)?
            }
            "declare-fun" => {
                let (sym, position) = self.symbol("a symbol")?;
                self.lparen()?;
                let mut params = Vec::new();
                while !self.at_rparen()? {
                    params.push(self.sort()?);
                }
                self.rparen()?;
                let result = self.sort()?;
                let typ = if params.is_empty() {
                    Typ::from(result)
                } else {
                    Typ::Fun(params, result)
                };
                self.declare(sym, typ, position)?
            }
            "define-fun" => {
                self.define_fun()?;
                self.rparen()?;
                return Ok(None);
            }
            "assert" => Command::Assert(self.formula("assert")?),
            "check-sat" => Command::CheckSat,
            "check-sat-assuming" => {
                self.lparen()?;
                let mut formulas = Vec::new();
                while !self.at_rparen()? {
                    formulas.push(self.formula("check-sat-assuming")?);
                }
                self.rparen()?;
                Command::CheckSatAssuming(formulas)
            }
            "push" | "pop" => {
                let n = if self.at_rparen()? {
                    1
                } else {
                    self.small_numeral("a numeral")?
                };
                if name == "push" {
                    self.parser.push(n);
                    Command::Push(n)
                } else if self.parser.pop(n) {
                    Command::Pop(n)
                } else {
                    return Err(ParseError {
                        position,
                        kind: ErrorKind::Pop {
                            requested: n,
                            pushed: self.parser.pushed,
                        },
                    });
                }
            }
            "get-model" => Command::GetModel,
            "get-value" => {
                self.lparen()?;
                let mut terms = Vec::new();
                while !self.at_rparen()? {
                    terms.push(self.term()?.expr);
                }
                self.rparen()?;
                Command::GetValue(terms)
            }
            "echo" => {
                let t = self.next("a string")?;
                let Token::Str(text) = t.token else {
                    return Err(unexpected("a string", &t));
                };
                Command::Echo(text)
            }
            "reset" => {
                self.parser.clear(false);
                self.parser.global_declarations = false;
                Command::Reset
            }
            "reset-assertions" => {
                let keep = self.parser.global_declarations;
                self.parser.clear(keep);
                Command::ResetAssertions
            }
            "exit" => Command::Exit,
            "get-assertions"
            | "get-assignment"
            | "get-info"
            | "get-option"
            | "get-proof"
            | "get-unsat-assumptions"
            | "get-unsat-core" => {
                while !self.at_rparen()? {
                    self.sexpr()?;
                }
                self.rparen()?;
                return Ok(Some(Command::Query(self.source_text(start))));
            }
            "declare-datatype" | "declare-datatypes" | "declare-sort" | "define-sort"
            | "define-fun-rec" | "define-funs-rec" | "define-const" => {
                return Err(ParseError {
                    position,
                    kind: ErrorKind::Unsupported(format!("the command `{name}`")),
                });
            }
            _ => {
                return Err(ParseError {
                    position,
                    kind: ErrorKind::UnknownCommand(name),
                })
            }
        };
        self.rparen()?;
        Ok(Some(command))
    }

    /// Declare a fresh symbol named `name`.
    fn declare(
        &mut self,
        name: String,
        typ: Typ,
        position: Position,
    ) -> Result<Command<'id>, ParseError> {
        let symbol = self.ctx.mk_symbol(&name, typ);
        self.parser
            .declare_scoped(name, Global::Symbol(symbol), position)?;
        Ok(Command::Declare(symbol))
    }

    /// The rest of `(define-fun f ((x S) ...) S body`.
    fn define_fun(&mut self) -> Result<(), ParseError> {
        let (name, position) = self.symbol("a symbol")?;
        self.lparen()?;
        let mut params: Vec<(String, TypFo)> = Vec::new();
        while !self.at_rparen()? {
            self.lparen()?;
            let (param, _) = self.symbol("a parameter name")?;
            let typ = self.sort()?;
            self.rparen()?;
            params.push((param, typ));
        }
        self.rparen()?;
        let result = self.sort()?;
        let body = self.bind_vars(&params, |s| s.term())?;
        if !crate::syntax::is_subtype(self.ctx.expr_typ(body.expr), result) {
            return Err(ParseError {
                position: body.position,
                kind: ErrorKind::Sort {
                    operator: name,
                    index: params.len(),
                    expected: sort_name(result).to_string(),
                    found: sort_name(self.ctx.expr_typ(body.expr)).to_string(),
                },
            });
        }
        let params = params.into_iter().map(|(_, typ)| typ).collect();
        self.parser.declare_scoped(
            name,
            Global::Define {
                params,
                body: body.expr,
            },
            position,
        )
    }

    /// Run `f` with `vars` bound as quantified variables, outermost first.
    fn bind_vars<R>(
        &mut self,
        vars: &[(String, TypFo)],
        f: impl FnOnce(&mut Self) -> Result<R, ParseError>,
    ) -> Result<R, ParseError> {
        for (name, typ) in vars {
            let level = self.depth;
            self.locals
                .entry(name.clone())
                .or_default()
                .push(Local::Var { level, typ: *typ });
            self.depth += 1;
        }
        let result = f(self);
        for (name, _) in vars.iter().rev() {
            self.unbind(name);
            self.depth -= 1;
        }
        result
    }

    /// Remove the innermost binding of `name`.
    fn unbind(&mut self, name: &str) {
        if let Some(stack) = self.locals.get_mut(name) {
            stack.pop();
            if stack.is_empty() {
                self.locals.remove(name);
            }
        }
    }
}
