//! Terms: elaboration of SMT-LIB terms into expressions of a context.

use super::lexer::Token;
use super::{
    sort_name, unexpected, ErrorKind, Global, Local, ParseError, Position, Session, OPERATORS,
    RESERVED,
};
use crate::num::{Rounding, QQ};
use crate::syntax::{
    is_subtype, shift_vars, substitute, AppError, ArithTerm, ArithTermView, ArrTerm, Expr, Formula,
    SubstError, TypArith, TypFo,
};

/// A term, and where it starts.
#[derive(Debug, Clone, Copy)]
pub(super) struct Arg<'id> {
    pub(super) expr: Expr<'id>,
    pub(super) position: Position,
}

/// An error for argument `index` of `operator`, whose sort is not one of
/// `expected`.
fn sort_error(
    operator: &str,
    index: usize,
    expected: &str,
    found: TypFo,
    at: Position,
) -> ParseError {
    ParseError {
        position: at,
        kind: ErrorKind::Sort {
            operator: operator.to_string(),
            index,
            expected: expected.to_string(),
            found: sort_name(found).to_string(),
        },
    }
}

/// If `name` is `-` followed by a numeral or decimal, the digits before and
/// after the point.
fn negative_literal(name: &str) -> Option<(&str, &str)> {
    let digits = |s: &str| !s.is_empty() && s.bytes().all(|b| b.is_ascii_digit());
    let rest = name.strip_prefix('-')?;
    match rest.split_once('.') {
        Some((whole, fraction)) if digits(whole) && digits(fraction) => Some((whole, fraction)),
        None if digits(rest) => Some((rest, "")),
        _ => None,
    }
}

impl<'id> Session<'_, '_, '_, 'id> {
    /// SMT-LIB's `(div a b)` for `Int` terms `a` and `b`: the Euclidean
    /// quotient, or [`Parser::division_by_zero`] of `a` if `b` is zero.
    /// `None` only if `a` or `b` is not `Int`.
    fn int_division(&mut self, a: ArithTerm<'id>, b: ArithTerm<'id>) -> Option<ArithTerm<'id>> {
        let by_zero = |s: &mut Self| -> Option<ArithTerm<'id>> {
            let f = s.parser.division_by_zero_in(s.ctx);
            match s.ctx.mk_app(f, &[a.into()]) {
                Ok(Expr::ArithTerm(t)) => Some(t),
                _ => None,
            }
        };
        match self.ctx.view_arith_term(b) {
            ArithTermView::Real(k) if k.is_zero() => by_zero(self),
            ArithTermView::Real(_) => self.ctx.mk_idiv(a, b, Rounding::Euclid).ok(),
            _ => {
                let quotient = self.ctx.mk_idiv(a, b, Rounding::Euclid).ok()?;
                let at_zero = by_zero(self)?;
                let zero = self.ctx.mk_zero();
                let is_zero = self.ctx.mk_eq(b, zero);
                Some(self.ctx.mk_arith_ite(is_zero, at_zero, quotient))
            }
        }
    }

    /// A term.
    pub(super) fn term(&mut self) -> Result<Arg<'id>, ParseError> {
        crate::stack::grow(|| self.term_unguarded())
    }

    /// A term that must be a formula, as the argument of `operator`.
    pub(super) fn formula(&mut self, operator: &str) -> Result<Formula<'id>, ParseError> {
        let arg = self.term()?;
        self.as_formula(operator, 0, arg)
    }

    fn term_unguarded(&mut self) -> Result<Arg<'id>, ParseError> {
        let t = self.next("a term")?;
        let position = t.position;
        let unsupported = |what: &str| ParseError {
            position,
            kind: ErrorKind::Unsupported(what.to_string()),
        };
        let expr = match &t.token {
            Token::Numeral(s) => self.literal(s, "", position)?,
            Token::Decimal(s) => {
                let (whole, fraction) = s.split_once('.').unwrap_or((s, ""));
                self.literal(whole, fraction, position)?
            }
            Token::BitVector(_) => return Err(unsupported("bit-vector literals")),
            Token::Str(_) => return Err(unsupported("string literals")),
            Token::Symbol { name, quoted } => {
                if !quoted && RESERVED.contains(&name.as_str()) {
                    return Err(unexpected("a term", &t));
                }
                self.identifier(name, position)?
            }
            Token::Keyword(_) | Token::RParen => return Err(unexpected("a term", &t)),
            Token::LParen => self.compound()?,
        };
        Ok(Arg { expr, position })
    }

    /// The literal `whole.fraction`.
    fn literal(
        &mut self,
        whole: &str,
        fraction: &str,
        position: Position,
    ) -> Result<Expr<'id>, ParseError> {
        let text = format!("{whole}{fraction}/1{}", "0".repeat(fraction.len()));
        match QQ::of_string(&text) {
            Some(q) => Ok(self.ctx.mk_real(q).into()),
            None => Err(ParseError {
                position,
                kind: ErrorKind::InvalidLiteral(format!("{whole}.{fraction}")),
            }),
        }
    }

    /// A name used as a term: a bound variable, a `let`-bound term, a
    /// constant, a nullary definition, `true` or `false`.
    fn identifier(&mut self, name: &str, position: Position) -> Result<Expr<'id>, ParseError> {
        if let Some(local) = self.locals.get(name).and_then(|s| s.last()).copied() {
            return match local {
                Local::Var { level, typ } => Ok(self.ctx.mk_var(self.depth - 1 - level, typ)),
                Local::Let { value, depth } => self.shifted(value, self.depth - depth, position),
            };
        }
        self.apply(name, position, &[])
    }

    /// `value`, built at `by` fewer binders, moved under them.
    fn shifted(
        &mut self,
        value: Expr<'id>,
        by: u32,
        position: Position,
    ) -> Result<Expr<'id>, ParseError> {
        if by == 0 || self.ctx.is_closed(value) {
            return Ok(value);
        }
        if let Some(e) = self.parser.shifted.get(&(value, by)) {
            return Ok(*e);
        }
        let id = shift_vars(self.ctx, 0, by, value.id()).map_err(|_| ParseError {
            position,
            kind: ErrorKind::IndexOverflow,
        })?;
        let e = self.ctx.id_to_expr_pub(id);
        self.parser.shifted.insert((value, by), e);
        Ok(e)
    }

    /// The rest of a parenthesized term, after its `(`.
    fn compound(&mut self) -> Result<Expr<'id>, ParseError> {
        let head = self.next("an operator")?;
        let position = head.position;
        match head.token {
            Token::Symbol {
                name,
                quoted: false,
            } if RESERVED.contains(&name.as_str()) => match name.as_str() {
                "let" => self.let_term(),
                "forall" => self.quantifier(true),
                "exists" => self.quantifier(false),
                "!" => self.annotation(),
                _ => Err(ParseError {
                    position,
                    kind: ErrorKind::Unsupported(format!("`{name}` terms")),
                }),
            },
            Token::Symbol { name, .. } => {
                let args = self.args()?;
                self.apply(&name, position, &args)
            }
            Token::LParen => self.indexed_application(),
            _ => Err(unexpected("an operator", &head)),
        }
    }

    /// Terms up to and including a `)`.
    fn args(&mut self) -> Result<Vec<Arg<'id>>, ParseError> {
        let mut args = Vec::new();
        while !self.at_rparen()? {
            args.push(self.term()?);
        }
        self.rparen()?;
        Ok(args)
    }

    /// The rest of `((_ op index...) arg...)`, after its second `(`. Only
    /// `divisible` is supported.
    fn indexed_application(&mut self) -> Result<Expr<'id>, ParseError> {
        let (underscore, quoted, position) = self.word("`_`")?;
        if quoted || underscore != "_" {
            return Err(ParseError {
                position,
                kind: ErrorKind::Unsupported(format!("`({underscore} ...)` as an operator")),
            });
        }
        let (op, position) = self.symbol("an indexed operator")?;
        let mut indices = Vec::new();
        while !self.at_rparen()? {
            indices.push(self.next("an index")?);
        }
        self.rparen()?;
        let args = self.args()?;
        let modulus = match (op.as_str(), indices.as_slice()) {
            ("divisible", [index]) => match &index.token {
                Token::Numeral(n) => QQ::of_string(n).filter(QQ::is_positive),
                _ => None,
            },
            _ => {
                return Err(ParseError {
                    position,
                    kind: ErrorKind::Unsupported(format!("the indexed operator `{op}`")),
                })
            }
        };
        let Some(modulus) = modulus else {
            return Err(ParseError {
                position,
                kind: ErrorKind::InvalidLiteral("the index of `divisible`".into()),
            });
        };
        self.arity("divisible", position, &args, 1, Some(1))?;
        let &[t] = args.as_slice() else {
            return Err(self.arity_error("divisible", position, "1", args.len()));
        };
        let t = self.int("divisible", 0, t)?;
        let m = self.ctx.mk_real(modulus);
        let r = self
            .ctx
            .mk_mod(t, m, Rounding::Euclid)
            .map_err(|_| sort_error("divisible", 0, "Int", TypFo::Real, position))?;
        let zero = self.ctx.mk_zero();
        Ok(self.ctx.mk_eq(r, zero).into())
    }

    /// The rest of `(let ((x term) ...) body)`, after `let`.
    fn let_term(&mut self) -> Result<Expr<'id>, ParseError> {
        self.lparen()?;
        let mut bindings: Vec<(String, Expr<'id>)> = Vec::new();
        loop {
            self.lparen()?;
            let (name, position) = self.symbol("a variable")?;
            let value = self.term()?.expr;
            self.rparen()?;
            if bindings.iter().any(|(n, _)| *n == name) {
                return Err(ParseError {
                    position,
                    kind: ErrorKind::AlreadyDeclared(name),
                });
            }
            bindings.push((name, value));
            if self.at_rparen()? {
                break;
            }
        }
        self.rparen()?;
        let depth = self.depth;
        for (name, value) in &bindings {
            self.locals
                .entry(name.clone())
                .or_default()
                .push(Local::Let {
                    value: *value,
                    depth,
                });
        }
        let body = self.term();
        for (name, _) in &bindings {
            self.unbind(name);
        }
        let body = body?;
        self.rparen()?;
        Ok(body.expr)
    }

    /// The rest of `(forall ((x S) ...) body)` (or `exists`), after the
    /// quantifier.
    fn quantifier(&mut self, forall: bool) -> Result<Expr<'id>, ParseError> {
        let operator = if forall { "forall" } else { "exists" };
        self.lparen()?;
        let mut vars = Vec::new();
        loop {
            self.lparen()?;
            let (name, _) = self.symbol("a variable")?;
            let typ = self.sort()?;
            self.rparen()?;
            vars.push((name, typ));
            if self.at_rparen()? {
                break;
            }
        }
        self.rparen()?;
        let body = self.bind_vars(&vars, |s| s.term())?;
        let mut formula = self.as_formula(operator, 1, body)?;
        self.rparen()?;
        for (name, typ) in vars.iter().rev() {
            let quantified = if forall {
                self.ctx.mk_forall(name, *typ, formula)
            } else {
                self.ctx.mk_exists(name, *typ, formula)
            };
            formula = quantified.map_err(|e| ParseError {
                position: body.position,
                kind: ErrorKind::Unsupported(format!("an ill-sorted body: {e:?}")),
            })?;
        }
        Ok(formula.into())
    }

    /// The rest of `(! term attribute...)`, after `!`.
    fn annotation(&mut self) -> Result<Expr<'id>, ParseError> {
        let term = self.term()?;
        loop {
            let t = self.next("an attribute")?;
            let Token::Keyword(keyword) = t.token else {
                return Err(unexpected("an attribute", &t));
            };
            if keyword == ":named" {
                let (name, position) = self.symbol("a name")?;
                if !self.ctx.is_closed(term.expr) {
                    return Err(ParseError {
                        position,
                        kind: ErrorKind::Unsupported(
                            "`:named` on a term with quantified variables".into(),
                        ),
                    });
                }
                self.parser.declare_scoped(
                    name,
                    Global::Define {
                        params: Vec::new(),
                        body: term.expr,
                    },
                    position,
                )?;
            } else if !matches!(
                self.peek()?.map(|t| &t.token),
                Some(Token::Keyword(_) | Token::RParen)
            ) {
                self.sexpr()?;
            }
            if self.at_rparen()? {
                break;
            }
        }
        self.rparen()?;
        Ok(term.expr)
    }

    /// `name` applied to `args` (none for a name used as a term).
    fn apply(
        &mut self,
        name: &str,
        position: Position,
        args: &[Arg<'id>],
    ) -> Result<Expr<'id>, ParseError> {
        if self.locals.contains_key(name) {
            return Err(self.arity_error(name, position, "0", args.len()));
        }
        match self.parser.globals.get(name).cloned() {
            Some(Global::Symbol(symbol)) => {
                let exprs: Vec<Expr<'id>> = args.iter().map(|a| a.expr).collect();
                self.ctx.mk_app(symbol, &exprs).map_err(|e| match e {
                    AppError::Arity {
                        expected, found, ..
                    } => self.arity_error(name, position, &expected.to_string(), found),
                    AppError::ArgType {
                        index,
                        expected,
                        found,
                        ..
                    } => {
                        let at = args.get(index).map_or(position, |a| a.position);
                        sort_error(name, index, sort_name(expected), found, at)
                    }
                })
            }
            Some(Global::Define { params, body }) => {
                if params.len() != args.len() {
                    return Err(self.arity_error(
                        name,
                        position,
                        &params.len().to_string(),
                        args.len(),
                    ));
                }
                for (index, (param, arg)) in params.iter().zip(args).enumerate() {
                    let found = self.ctx.expr_typ(arg.expr);
                    if !is_subtype(found, *param) {
                        return Err(sort_error(
                            name,
                            index,
                            sort_name(*param),
                            found,
                            arg.position,
                        ));
                    }
                }
                if args.is_empty() {
                    return Ok(body);
                }
                // Variable `i` of the body is parameter `n - 1 - i`.
                let n = args.len();
                let fallback = args.first().map_or(body, |a| a.expr);
                let at = |i: u32, _| {
                    usize::try_from(i)
                        .ok()
                        .and_then(|i| n.checked_sub(i + 1))
                        .and_then(|j| args.get(j))
                        .map_or(fallback, |a| a.expr)
                };
                substitute(self.ctx, &at, body).map_err(|e| ParseError {
                    position,
                    kind: match e {
                        SubstError::Overflow(_) => ErrorKind::IndexOverflow,
                        e => ErrorKind::Unsupported(format!("an ill-sorted definition: {e:?}")),
                    },
                })
            }
            None => match negative_literal(name) {
                Some((whole, fraction)) if args.is_empty() => {
                    let q = self.literal(whole, fraction, position)?;
                    match q {
                        Expr::ArithTerm(t) => Ok(self.negate(t).into()),
                        e => Ok(e),
                    }
                }
                _ => self.builtin(name, position, args),
            },
        }
    }

    fn arity_error(
        &self,
        operator: &str,
        at: Position,
        expected: &str,
        found: usize,
    ) -> ParseError {
        ParseError {
            position: at,
            kind: ErrorKind::Arity {
                operator: operator.to_string(),
                expected: expected.to_string(),
                found,
            },
        }
    }

    /// Check that `operator` has at least `min` and at most `max` arguments.
    fn arity(
        &self,
        operator: &str,
        at: Position,
        args: &[Arg<'id>],
        min: usize,
        max: Option<usize>,
    ) -> Result<(), ParseError> {
        let n = args.len();
        if n >= min && max.is_none_or(|max| n <= max) {
            return Ok(());
        }
        let expected = match max {
            Some(max) if max == min => min.to_string(),
            Some(max) => format!("{min} to {max}"),
            None => format!("at least {min}"),
        };
        Err(self.arity_error(operator, at, &expected, n))
    }

    fn as_formula(
        &self,
        operator: &str,
        index: usize,
        arg: Arg<'id>,
    ) -> Result<Formula<'id>, ParseError> {
        match arg.expr {
            Expr::Formula(f) => Ok(f),
            e => Err(sort_error(
                operator,
                index,
                "Bool",
                self.ctx.expr_typ(e),
                arg.position,
            )),
        }
    }

    fn arith(
        &self,
        operator: &str,
        index: usize,
        arg: Arg<'id>,
    ) -> Result<ArithTerm<'id>, ParseError> {
        match arg.expr {
            Expr::ArithTerm(t) => Ok(t),
            e => Err(sort_error(
                operator,
                index,
                "Int or Real",
                self.ctx.expr_typ(e),
                arg.position,
            )),
        }
    }

    fn int(
        &self,
        operator: &str,
        index: usize,
        arg: Arg<'id>,
    ) -> Result<ArithTerm<'id>, ParseError> {
        match arg.expr {
            Expr::ArithTerm(t) if self.ctx.arith_term_typ(t) == TypArith::Int => Ok(t),
            e => Err(sort_error(
                operator,
                index,
                "Int",
                self.ctx.expr_typ(e),
                arg.position,
            )),
        }
    }

    fn array(
        &self,
        operator: &str,
        index: usize,
        arg: Arg<'id>,
    ) -> Result<ArrTerm<'id>, ParseError> {
        match arg.expr {
            Expr::ArrTerm(t) => Ok(t),
            e => Err(sort_error(
                operator,
                index,
                "(Array Int Int)",
                self.ctx.expr_typ(e),
                arg.position,
            )),
        }
    }

    fn formulas(&self, operator: &str, args: &[Arg<'id>]) -> Result<Vec<Formula<'id>>, ParseError> {
        args.iter()
            .enumerate()
            .map(|(i, a)| self.as_formula(operator, i, *a))
            .collect()
    }

    fn ariths(&self, operator: &str, args: &[Arg<'id>]) -> Result<Vec<ArithTerm<'id>>, ParseError> {
        args.iter()
            .enumerate()
            .map(|(i, a)| self.arith(operator, i, *a))
            .collect()
    }

    /// `-t`, folded into a literal if `t` is one.
    fn negate(&mut self, t: ArithTerm<'id>) -> ArithTerm<'id> {
        match self.ctx.view_arith_term(t) {
            ArithTermView::Real(q) => self.ctx.mk_real(-q),
            _ => self.ctx.mk_neg(t),
        }
    }

    /// The conjunction of `rel` on each adjacent pair of `terms`: a
    /// chainable operator.
    fn chain<T: Copy>(
        &mut self,
        terms: &[T],
        mut rel: impl FnMut(&mut Self, T, T) -> Formula<'id>,
    ) -> Formula<'id> {
        let mut pairs = Vec::new();
        for w in terms.windows(2) {
            if let &[a, b] = w {
                pairs.push(rel(self, a, b));
            }
        }
        match pairs.as_slice() {
            [single] => *single,
            _ => self.ctx.mk_and(&pairs),
        }
    }

    /// The equality of `a` and `b`, which must be of the same kind (see
    /// [`Self::same_kind`]).
    fn equal(&mut self, a: Expr<'id>, b: Expr<'id>) -> Formula<'id> {
        match (a, b) {
            (Expr::Formula(p), Expr::Formula(q)) => self.ctx.mk_iff(p, q),
            (Expr::ArrTerm(p), Expr::ArrTerm(q)) => self.ctx.mk_arr_eq(p, q),
            (Expr::ArithTerm(p), Expr::ArithTerm(q)) => self.ctx.mk_eq(p, q),
            // Callers check that the kinds agree.
            _ => self.ctx.mk_false(),
        }
    }

    /// Check that every argument has the kind of the first, for `=` and
    /// `distinct`.
    fn same_kind(&self, operator: &str, args: &[Arg<'id>]) -> Result<(), ParseError> {
        let kind = |e: &Expr<'id>| std::mem::discriminant(e);
        let Some(first) = args.first() else {
            return Ok(());
        };
        for (index, arg) in args.iter().enumerate().skip(1) {
            if kind(&arg.expr) != kind(&first.expr) {
                let expected = sort_name(self.ctx.expr_typ(first.expr));
                let expected = if matches!(first.expr, Expr::ArithTerm(_)) {
                    "Int or Real"
                } else {
                    expected
                };
                return Err(sort_error(
                    operator,
                    index,
                    expected,
                    self.ctx.expr_typ(arg.expr),
                    arg.position,
                ));
            }
        }
        Ok(())
    }

    /// An operator of the supported theories applied to `args`.
    fn builtin(
        &mut self,
        name: &str,
        at: Position,
        args: &[Arg<'id>],
    ) -> Result<Expr<'id>, ParseError> {
        // Each arm checks the arity first; `wrong` is for argument lists
        // that the check has already excluded.
        let wrong = |s: &Self| s.arity_error(name, at, "a different number of", args.len());
        let expr: Expr<'id> = match name {
            "true" | "false" => {
                self.arity(name, at, args, 0, Some(0))?;
                if name == "true" {
                    self.ctx.mk_true().into()
                } else {
                    self.ctx.mk_false().into()
                }
            }
            "not" => {
                self.arity(name, at, args, 1, Some(1))?;
                let &[f] = self.formulas(name, args)?.as_slice() else {
                    return Err(wrong(self));
                };
                self.ctx.mk_not(f).into()
            }
            "and" | "or" => {
                self.arity(name, at, args, 1, None)?;
                let fs = self.formulas(name, args)?;
                if name == "and" {
                    self.ctx.mk_and(&fs).into()
                } else {
                    self.ctx.mk_or(&fs).into()
                }
            }
            "xor" => {
                self.arity(name, at, args, 2, None)?;
                let fs = self.formulas(name, args)?;
                let Some((&first, rest)) = fs.split_first() else {
                    return Err(wrong(self));
                };
                let mut acc = first;
                for &f in rest {
                    let iff = self.ctx.mk_iff(acc, f);
                    acc = self.ctx.mk_not(iff);
                }
                acc.into()
            }
            "=>" => {
                self.arity(name, at, args, 2, None)?;
                let fs = self.formulas(name, args)?;
                let Some((&last, rest)) = fs.split_last() else {
                    return Err(wrong(self));
                };
                let mut acc = last;
                for &f in rest.iter().rev() {
                    acc = self.ctx.mk_if(f, acc);
                }
                acc.into()
            }
            "=" => {
                self.arity(name, at, args, 2, None)?;
                self.same_kind(name, args)?;
                let exprs: Vec<Expr<'id>> = args.iter().map(|a| a.expr).collect();
                self.chain(&exprs, |s, x, y| s.equal(x, y)).into()
            }
            "distinct" => {
                self.arity(name, at, args, 2, None)?;
                self.same_kind(name, args)?;
                let mut different = Vec::new();
                for (i, x) in args.iter().enumerate() {
                    for y in args.iter().skip(i + 1) {
                        let eq = self.equal(x.expr, y.expr);
                        different.push(self.ctx.mk_not(eq));
                    }
                }
                self.ctx.mk_and(&different).into()
            }
            "ite" => {
                self.arity(name, at, args, 3, Some(3))?;
                let &[c, x, y] = args else {
                    return Err(wrong(self));
                };
                let c = self.as_formula(name, 0, c)?;
                match (x.expr, y.expr) {
                    (Expr::Formula(p), Expr::Formula(q)) => self.ctx.mk_formula_ite(c, p, q).into(),
                    (Expr::ArithTerm(p), Expr::ArithTerm(q)) => {
                        self.ctx.mk_arith_ite(c, p, q).into()
                    }
                    (Expr::ArrTerm(p), Expr::ArrTerm(q)) => self.ctx.mk_arr_ite(c, p, q).into(),
                    _ => {
                        let expected = if matches!(x.expr, Expr::ArithTerm(_)) {
                            "Int or Real"
                        } else {
                            sort_name(self.ctx.expr_typ(x.expr))
                        };
                        let found = self.ctx.expr_typ(y.expr);
                        return Err(sort_error(name, 2, expected, found, y.position));
                    }
                }
            }
            "+" | "*" => {
                self.arity(name, at, args, 1, None)?;
                let ts = self.ariths(name, args)?;
                if name == "+" {
                    self.ctx.mk_add(&ts).into()
                } else {
                    self.ctx.mk_mul(&ts).into()
                }
            }
            "-" => {
                self.arity(name, at, args, 1, None)?;
                let ts = self.ariths(name, args)?;
                match ts.as_slice() {
                    &[t] => self.negate(t).into(),
                    &[first, ref rest @ ..] => {
                        let mut terms = vec![first];
                        for &t in rest {
                            terms.push(self.negate(t));
                        }
                        self.ctx.mk_add(&terms).into()
                    }
                    [] => return Err(wrong(self)),
                }
            }
            "/" => {
                self.arity(name, at, args, 2, None)?;
                let ts = self.ariths(name, args)?;
                let Some((&first, rest)) = ts.split_first() else {
                    return Err(wrong(self));
                };
                let mut acc = first;
                for &t in rest {
                    acc = match (self.ctx.view_arith_term(acc), self.ctx.view_arith_term(t)) {
                        (ArithTermView::Real(p), ArithTermView::Real(q)) => match p.checked_div(&q)
                        {
                            Some(r) => self.ctx.mk_real(r),
                            None => self.ctx.mk_div(acc, t),
                        },
                        _ => self.ctx.mk_div(acc, t),
                    };
                }
                acc.into()
            }
            "div" => {
                self.arity(name, at, args, 2, None)?;
                let ts = args
                    .iter()
                    .enumerate()
                    .map(|(i, a)| self.int(name, i, *a))
                    .collect::<Result<Vec<_>, _>>()?;
                let Some((&first, rest)) = ts.split_first() else {
                    return Err(wrong(self));
                };
                let mut acc = first;
                for &t in rest {
                    acc = self.int_division(acc, t).ok_or_else(|| wrong(self))?;
                }
                acc.into()
            }
            "mod" => {
                self.arity(name, at, args, 2, Some(2))?;
                let &[x, y] = args else {
                    return Err(wrong(self));
                };
                let x = self.int(name, 0, x)?;
                let y = self.int(name, 1, y)?;
                self.ctx
                    .mk_mod(x, y, Rounding::Euclid)
                    .map_err(|_| wrong(self))?
                    .into()
            }
            "abs" | "to_real" | "to_int" | "is_int" => {
                self.arity(name, at, args, 1, Some(1))?;
                let &[x] = args else {
                    return Err(wrong(self));
                };
                let x = self.arith(name, 0, x)?;
                match name {
                    "abs" => {
                        let zero = self.ctx.mk_zero();
                        let nonneg = self.ctx.mk_leq(zero, x);
                        let neg = self.ctx.mk_neg(x);
                        self.ctx.mk_arith_ite(nonneg, x, neg).into()
                    }
                    "to_real" => x.into(),
                    "to_int" => self.ctx.mk_floor(x).into(),
                    _ => {
                        let floor = self.ctx.mk_floor(x);
                        self.ctx.mk_eq(floor, x).into()
                    }
                }
            }
            "<" | "<=" | ">" | ">=" => {
                self.arity(name, at, args, 2, None)?;
                let ts = self.ariths(name, args)?;
                self.chain(&ts, |s, x, y| match name {
                    "<" => s.ctx.mk_lt(x, y),
                    "<=" => s.ctx.mk_leq(x, y),
                    ">" => s.ctx.mk_lt(y, x),
                    _ => s.ctx.mk_leq(y, x),
                })
                .into()
            }
            "select" => {
                self.arity(name, at, args, 2, Some(2))?;
                let &[arr, i] = args else {
                    return Err(wrong(self));
                };
                let arr = self.array(name, 0, arr)?;
                let i = self.int(name, 1, i)?;
                self.ctx.mk_select(arr, i).map_err(|_| wrong(self))?.into()
            }
            "store" => {
                self.arity(name, at, args, 3, Some(3))?;
                let &[arr, i, v] = args else {
                    return Err(wrong(self));
                };
                let arr = self.array(name, 0, arr)?;
                let i = self.int(name, 1, i)?;
                let v = self.int(name, 2, v)?;
                self.ctx
                    .mk_store(arr, i, v)
                    .map_err(|_| wrong(self))?
                    .into()
            }
            _ if OPERATORS.contains(&name) => {
                // `divisible` is only an indexed operator.
                return Err(ParseError {
                    position: at,
                    kind: ErrorKind::Unsupported(format!("`{name}` without indices")),
                });
            }
            _ => {
                return Err(ParseError {
                    position: at,
                    kind: ErrorKind::UnknownSymbol(name.to_string()),
                })
            }
        };
        Ok(expr)
    }
}
