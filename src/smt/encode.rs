//! Translation of expressions into backend terms.
//!
//! The translation follows SMT-LIB's sorts: an `Int` used where a `Real` is
//! expected is converted with [`Op::ToReal`], `floor` is `to_int`, and
//! division and `mod` are guarded so that division by zero is an
//! uninterpreted function of the dividend (one for `/`, one for `mod`),
//! which the model then reports.

use super::{Backend, Error, Op, SmtSolver};
use crate::num::QQ;
use crate::syntax::{
    ArithTerm, ArithTermView, ArrTermView, Atom, Context, Expr, Formula, FormulaView, Proposition,
    Symbol, Typ, TypFo,
};

/// The subexpressions of `expr`, each with the type of the binder `expr`
/// puts it under, if any (the body of a quantifier).
pub(super) fn children<'id>(
    ctx: &Context<'id>,
    expr: Expr<'id>,
) -> Vec<(Expr<'id>, Option<TypFo>)> {
    let at = |es: Vec<Expr<'id>>| es.into_iter().map(|e| (e, None)).collect();
    match expr {
        Expr::Formula(f) => match ctx.view_formula(f) {
            FormulaView::True | FormulaView::False => Vec::new(),
            FormulaView::And(fs) | FormulaView::Or(fs) => {
                at(fs.into_iter().map(Expr::from).collect())
            }
            FormulaView::Not(g) => at(vec![g.into()]),
            FormulaView::Quantify(_, _, typ, body) => vec![(body.into(), Some(typ))],
            FormulaView::Atom(Atom::Arith(_, a, b)) => at(vec![a.into(), b.into()]),
            FormulaView::Atom(Atom::ArrEq(a, b)) => at(vec![a.into(), b.into()]),
            FormulaView::Proposition(Proposition::Var(_)) => Vec::new(),
            FormulaView::Proposition(Proposition::App(_, args)) => at(args),
            FormulaView::Ite(c, t, e) => at(vec![c.into(), t.into(), e.into()]),
        },
        Expr::ArithTerm(t) => match ctx.view_arith_term(t) {
            ArithTermView::Real(_) | ArithTermView::Var(..) => Vec::new(),
            ArithTermView::App(_, args) => at(args),
            ArithTermView::Add(ts) | ArithTermView::Mul(ts) => {
                at(ts.into_iter().map(Expr::from).collect())
            }
            ArithTermView::Div(a, b) | ArithTermView::Mod(a, b) => at(vec![a.into(), b.into()]),
            ArithTermView::Floor(a) | ArithTermView::Neg(a) => at(vec![a.into()]),
            ArithTermView::Ite(c, a, b) => at(vec![c.into(), a.into(), b.into()]),
            ArithTermView::Select(a, i) => at(vec![a.into(), i.into()]),
        },
        Expr::ArrTerm(t) => match ctx.view_arr_term(t) {
            ArrTermView::Var(_) => Vec::new(),
            ArrTermView::App(_, args) => at(args),
            ArrTermView::Store(a, i, v) => at(vec![a.into(), i.into(), v.into()]),
            ArrTermView::Ite(c, a, b) => at(vec![c.into(), a.into(), b.into()]),
        },
    }
}

/// Is `t` a nonzero literal (so dividing by it needs no guard)?
fn nonzero_literal<'id>(ctx: &Context<'id>, t: ArithTerm<'id>) -> bool {
    matches!(ctx.view_arith_term(t), ArithTermView::Real(q) if !q.is_zero())
}

impl<'id, B: Backend> SmtSolver<'id, B> {
    /// Translate a closed formula.
    pub(super) fn encode_formula(
        &mut self,
        ctx: &Context<'id>,
        formula: Formula<'id>,
    ) -> Result<B::Term, Error> {
        self.encode(ctx, formula.into(), 0)
    }

    /// The cache key of `expr` in `scope`: closed expressions mean the same
    /// in every scope.
    fn key(ctx: &Context<'id>, expr: Expr<'id>, scope: u32) -> (crate::syntax::ExprId, u32) {
        (expr.id(), if ctx.is_closed(expr) { 0 } else { scope })
    }

    /// Translate `root`, which occurs in `scope`, children first, without
    /// recursion.
    fn encode(
        &mut self,
        ctx: &Context<'id>,
        root: Expr<'id>,
        scope: u32,
    ) -> Result<B::Term, Error> {
        let mut stack = vec![(root, scope, false)];
        while let Some((expr, scope, expanded)) = stack.pop() {
            if self.terms.contains_key(&Self::key(ctx, expr, scope)) {
                continue;
            }
            if expanded {
                let term = self.build(ctx, expr, scope)?;
                self.terms.insert(Self::key(ctx, expr, scope), term);
            } else {
                stack.push((expr, scope, true));
                for (child, binder) in children(ctx, expr) {
                    let s = match binder {
                        Some(typ) => self.scopes.enter(scope, typ),
                        None => scope,
                    };
                    if !self.terms.contains_key(&Self::key(ctx, child, s)) {
                        stack.push((child, s, false));
                    }
                }
            }
        }
        self.get(ctx, root, scope)
    }

    /// The translation of an expression already translated.
    fn get(&self, ctx: &Context<'id>, expr: Expr<'id>, scope: u32) -> Result<B::Term, Error> {
        match self.terms.get(&Self::key(ctx, expr, scope)) {
            Some(t) => Ok(t.clone()),
            None => Err(Error::Backend("subterm translated out of order".into())),
        }
    }

    /// The translation of `expr`, converted to sort `typ` if it is an `Int`
    /// and `typ` is `Real`.
    fn get_as(
        &mut self,
        ctx: &Context<'id>,
        expr: Expr<'id>,
        scope: u32,
        typ: TypFo,
    ) -> Result<B::Term, Error> {
        let t = self.get(ctx, expr, scope)?;
        if typ == TypFo::Real && ctx.expr_typ(expr) == TypFo::Int {
            self.backend.op(Op::ToReal, &[t])
        } else {
            Ok(t)
        }
    }

    /// Apply an associative operator, with its unit for no operands.
    fn nary(&mut self, op: Op, mut args: Vec<B::Term>, unit: B::Term) -> Result<B::Term, Error> {
        match args.len() {
            0 => Ok(unit),
            1 => Ok(args.swap_remove(0)),
            _ => self.backend.op(op, &args),
        }
    }

    /// Variable `index` of `scope`, used at type `typ`: the variable of the
    /// binder `index` binders out, converted to `Real` if the binder is
    /// `Int` and `typ` is `Real`.
    fn var(&mut self, index: u32, scope: u32, typ: TypFo) -> Result<B::Term, Error> {
        let Some((level, binder)) = self.scopes.binder(scope, index) else {
            return Err(Error::NotClosed);
        };
        let v = self.bound_var(level, binder)?;
        match (binder, typ) {
            (TypFo::Int, TypFo::Real) => self.backend.op(Op::ToReal, &[v]),
            _ if binder == typ => Ok(v),
            _ => Err(Error::Unsupported(format!(
                "variable bound at type {binder:?} used at type {typ:?}"
            ))),
        }
    }

    /// The variable bound by a binder under `level` binders.
    fn bound_var(&mut self, level: u32, typ: TypFo) -> Result<B::Term, Error> {
        if let Some(t) = self.bound.get(&(level, typ)) {
            return Ok(t.clone());
        }
        let name = self.fresh_name(&format!("ark!bound{level}"));
        let sort = self.backend.sort(typ);
        let t = self.backend.bound_var(&name, &sort)?;
        self.bound.insert((level, typ), t.clone());
        Ok(t)
    }

    /// The declaration of `symbol`, made on first use.
    pub(super) fn symbol(
        &mut self,
        ctx: &Context<'id>,
        symbol: Symbol<'id>,
    ) -> Result<B::Fun, Error> {
        if let Some(f) = self.symbols.get(&symbol) {
            return Ok(f.clone());
        }
        let name = self.fresh_name(ctx.show_symbol(symbol));
        let (params, result) = match ctx.typ_symbol(symbol) {
            Typ::Fun(params, result) => (params.clone(), *result),
            Typ::Int => (Vec::new(), TypFo::Int),
            Typ::Real => (Vec::new(), TypFo::Real),
            Typ::Bool => (Vec::new(), TypFo::Bool),
            Typ::Arr => (Vec::new(), TypFo::Arr),
        };
        let params: Vec<B::Sort> = params.into_iter().map(|t| self.backend.sort(t)).collect();
        let result = self.backend.sort(result);
        let f = self.backend.declare(&name, &params, &result)?;
        self.symbols.insert(symbol, f.clone());
        Ok(f)
    }

    /// An application of `symbol` to `args`, converted to its parameter
    /// types.
    fn app(
        &mut self,
        ctx: &Context<'id>,
        symbol: Symbol<'id>,
        args: &[Expr<'id>],
        scope: u32,
    ) -> Result<B::Term, Error> {
        let f = self.symbol(ctx, symbol)?;
        let params = match ctx.typ_symbol(symbol) {
            Typ::Fun(params, _) => params.clone(),
            _ => Vec::new(),
        };
        let mut terms = Vec::with_capacity(args.len());
        for (arg, typ) in args.iter().zip(params) {
            terms.push(self.get_as(ctx, *arg, scope, typ)?);
        }
        self.backend.apply(&f, &terms)
    }

    /// The function standing for division by zero (`mod` if `modulo`).
    fn by_zero(&mut self, modulo: bool) -> Result<B::Fun, Error> {
        let slot = if modulo {
            &self.mod_by_zero
        } else {
            &self.div_by_zero
        };
        if let Some(f) = slot {
            return Ok(f.clone());
        }
        let (base, typ) = if modulo {
            ("ark!mod0", TypFo::Int)
        } else {
            ("ark!div0", TypFo::Real)
        };
        let name = self.fresh_name(base);
        let sort = self.backend.sort(typ);
        let f = self
            .backend
            .declare(&name, std::slice::from_ref(&sort), &sort)?;
        if modulo {
            self.mod_by_zero = Some(f.clone());
        } else {
            self.div_by_zero = Some(f.clone());
        }
        Ok(f)
    }

    /// `op(a, b)` (division or `mod`), or `by_zero(a)` if `b` is zero.
    fn guarded(
        &mut self,
        op: Op,
        a: B::Term,
        b: B::Term,
        divisor_nonzero: bool,
    ) -> Result<B::Term, Error> {
        let quotient = self.backend.op(op, &[a.clone(), b.clone()])?;
        if divisor_nonzero {
            return Ok(quotient);
        }
        let modulo = op == Op::Mod;
        let zero = self.backend.numeral(&QQ::zero(), modulo)?;
        let is_zero = self.backend.op(Op::Eq, &[b, zero])?;
        let f = self.by_zero(modulo)?;
        let by_zero = self.backend.apply(&f, &[a])?;
        self.backend.op(Op::Ite, &[is_zero, by_zero, quotient])
    }

    /// Translate `expr`, whose children are translated.
    fn build(&mut self, ctx: &Context<'id>, expr: Expr<'id>, scope: u32) -> Result<B::Term, Error> {
        match expr {
            Expr::Formula(f) => self.build_formula(ctx, f, scope),
            Expr::ArithTerm(t) => self.build_arith(ctx, t, scope),
            Expr::ArrTerm(t) => match ctx.view_arr_term(t) {
                ArrTermView::Var(i) => self.var(i, scope, TypFo::Arr),
                ArrTermView::App(sym, args) => self.app(ctx, sym, &args, scope),
                ArrTermView::Store(a, i, v) => {
                    let args = [
                        self.get(ctx, a.into(), scope)?,
                        self.get(ctx, i.into(), scope)?,
                        self.get(ctx, v.into(), scope)?,
                    ];
                    self.backend.op(Op::Store, &args)
                }
                ArrTermView::Ite(c, a, b) => {
                    let args = [
                        self.get(ctx, c.into(), scope)?,
                        self.get(ctx, a.into(), scope)?,
                        self.get(ctx, b.into(), scope)?,
                    ];
                    self.backend.op(Op::Ite, &args)
                }
            },
        }
    }

    fn build_formula(
        &mut self,
        ctx: &Context<'id>,
        f: Formula<'id>,
        scope: u32,
    ) -> Result<B::Term, Error> {
        match ctx.view_formula(f) {
            FormulaView::True => self.backend.boolean(true),
            FormulaView::False => self.backend.boolean(false),
            FormulaView::And(fs) | FormulaView::Or(fs) => {
                let and = matches!(ctx.view_formula(f), FormulaView::And(_));
                let args = fs
                    .into_iter()
                    .map(|g| self.get(ctx, g.into(), scope))
                    .collect::<Result<Vec<_>, _>>()?;
                let unit = self.backend.boolean(and)?;
                self.nary(if and { Op::And } else { Op::Or }, args, unit)
            }
            FormulaView::Not(g) => {
                let t = self.get(ctx, g.into(), scope)?;
                self.backend.op(Op::Not, &[t])
            }
            FormulaView::Quantify(q, _, typ, body) => {
                let var = self.bound_var(self.scopes.depth(scope), typ)?;
                let inner = self.scopes.enter(scope, typ);
                let body = self.get(ctx, body.into(), inner)?;
                self.backend.quantify(q, &var, &body)
            }
            FormulaView::Atom(Atom::Arith(cmp, a, b)) => {
                let real = ctx.expr_typ(a) == TypFo::Real || ctx.expr_typ(b) == TypFo::Real;
                let typ = if real { TypFo::Real } else { TypFo::Int };
                let args = [
                    self.get_as(ctx, a.into(), scope, typ)?,
                    self.get_as(ctx, b.into(), scope, typ)?,
                ];
                let op = match cmp {
                    crate::syntax::ArithCmp::Eq => Op::Eq,
                    crate::syntax::ArithCmp::Leq => Op::Leq,
                    crate::syntax::ArithCmp::Lt => Op::Lt,
                };
                self.backend.op(op, &args)
            }
            FormulaView::Atom(Atom::ArrEq(a, b)) => {
                let args = [
                    self.get(ctx, a.into(), scope)?,
                    self.get(ctx, b.into(), scope)?,
                ];
                self.backend.op(Op::Eq, &args)
            }
            FormulaView::Proposition(Proposition::Var(i)) => self.var(i, scope, TypFo::Bool),
            FormulaView::Proposition(Proposition::App(sym, args)) => {
                self.app(ctx, sym, &args, scope)
            }
            FormulaView::Ite(c, t, e) => {
                let args = [
                    self.get(ctx, c.into(), scope)?,
                    self.get(ctx, t.into(), scope)?,
                    self.get(ctx, e.into(), scope)?,
                ];
                self.backend.op(Op::Ite, &args)
            }
        }
    }

    fn build_arith(
        &mut self,
        ctx: &Context<'id>,
        t: ArithTerm<'id>,
        scope: u32,
    ) -> Result<B::Term, Error> {
        let typ = ctx.expr_typ(t);
        match ctx.view_arith_term(t) {
            ArithTermView::Real(q) => self.backend.numeral(&q, typ == TypFo::Int),
            ArithTermView::Var(i, var_typ) => self.var(i, scope, var_typ.into()),
            ArithTermView::App(sym, args) => self.app(ctx, sym, &args, scope),
            ArithTermView::Add(ts) | ArithTermView::Mul(ts) => {
                let add = matches!(ctx.view_arith_term(t), ArithTermView::Add(_));
                let args = ts
                    .into_iter()
                    .map(|s| self.get_as(ctx, s.into(), scope, typ))
                    .collect::<Result<Vec<_>, _>>()?;
                let unit = self
                    .backend
                    .numeral(&QQ::of_i64(i64::from(!add)), typ == TypFo::Int)?;
                self.nary(if add { Op::Add } else { Op::Mul }, args, unit)
            }
            ArithTermView::Neg(a) => {
                let a = self.get(ctx, a.into(), scope)?;
                self.backend.op(Op::Neg, &[a])
            }
            ArithTermView::Div(a, b) => {
                let x = self.get_as(ctx, a.into(), scope, TypFo::Real)?;
                let y = self.get_as(ctx, b.into(), scope, TypFo::Real)?;
                self.guarded(Op::Div, x, y, nonzero_literal(ctx, b))
            }
            ArithTermView::Mod(a, b) => {
                let x = self.get(ctx, a.into(), scope)?;
                let y = self.get(ctx, b.into(), scope)?;
                self.guarded(Op::Mod, x, y, nonzero_literal(ctx, b))
            }
            ArithTermView::Floor(a) => {
                let x = self.get(ctx, a.into(), scope)?;
                if ctx.expr_typ(a) == TypFo::Int {
                    Ok(x)
                } else {
                    self.backend.op(Op::Floor, &[x])
                }
            }
            ArithTermView::Ite(c, a, b) => {
                let args = [
                    self.get(ctx, c.into(), scope)?,
                    self.get_as(ctx, a.into(), scope, typ)?,
                    self.get_as(ctx, b.into(), scope, typ)?,
                ];
                self.backend.op(Op::Ite, &args)
            }
            ArithTermView::Select(a, i) => {
                let args = [
                    self.get(ctx, a.into(), scope)?,
                    self.get(ctx, i.into(), scope)?,
                ];
                self.backend.op(Op::Select, &args)
            }
        }
    }
}
