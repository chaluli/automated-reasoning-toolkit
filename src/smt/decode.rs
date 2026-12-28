//! Reading models back from a backend.

use hashbrown::HashMap;

use super::{Backend, Error, Op, SmtSolver, View};
use crate::interpretation::{ArrayValue, Interpretation, Value};
use crate::num::{Rounding, QQ, ZZ};
use crate::syntax::{ArithTerm, Context, Expr, Formula, Typ, TypFo};

fn arith<'id>(e: Expr<'id>) -> Result<ArithTerm<'id>, Error> {
    match e {
        Expr::ArithTerm(t) => Ok(t),
        _ => Err(Error::Unsupported(
            "non-numeric operand in a model value".into(),
        )),
    }
}

fn formula<'id>(e: Expr<'id>) -> Result<Formula<'id>, Error> {
    match e {
        Expr::Formula(f) => Ok(f),
        _ => Err(Error::Unsupported(
            "non-Boolean operand in a model value".into(),
        )),
    }
}

fn arith_args<'id>(args: &[Expr<'id>]) -> Result<Vec<ArithTerm<'id>>, Error> {
    args.iter().map(|e| arith(*e)).collect()
}

fn formula_args<'id>(args: &[Expr<'id>]) -> Result<Vec<Formula<'id>>, Error> {
    args.iter().map(|e| formula(*e)).collect()
}

/// The operands of a binary operator.
fn two<T: Copy>(args: &[T]) -> Result<(T, T), Error> {
    match args {
        [a, b] => Ok((*a, *b)),
        _ => Err(Error::Unsupported(
            "binary operator with other arity".into(),
        )),
    }
}

/// Build `op(args)` in `ctx`.
fn build<'id>(ctx: &mut Context<'id>, op: Op, args: &[Expr<'id>]) -> Result<Expr<'id>, Error> {
    let unsupported = |what: &str| Err(Error::Unsupported(what.into()));
    Ok(match op {
        Op::And => ctx.mk_and(&formula_args(args)?).into(),
        Op::Or => ctx.mk_or(&formula_args(args)?).into(),
        Op::Not => match args {
            [a] => ctx.mk_not(formula(*a)?).into(),
            _ => return unsupported("negation with other arity"),
        },
        Op::Implies => {
            let (a, b) = two(&formula_args(args)?)?;
            ctx.mk_if(a, b).into()
        }
        Op::Ite => match args {
            [c, Expr::ArithTerm(a), Expr::ArithTerm(b)] => {
                ctx.mk_arith_ite(formula(*c)?, *a, *b).into()
            }
            [c, Expr::Formula(a), Expr::Formula(b)] => {
                ctx.mk_formula_ite(formula(*c)?, *a, *b).into()
            }
            _ => return unsupported("if-then-else over arrays or with other arity"),
        },
        Op::Eq => match two(args)? {
            (Expr::ArithTerm(a), Expr::ArithTerm(b)) => ctx.mk_eq(a, b).into(),
            (Expr::Formula(a), Expr::Formula(b)) => ctx.mk_iff(a, b).into(),
            _ => return unsupported("equality of arrays"),
        },
        Op::Leq | Op::Lt | Op::Geq | Op::Gt => {
            let (a, b) = two(&arith_args(args)?)?;
            match op {
                Op::Leq => ctx.mk_leq(a, b),
                Op::Lt => ctx.mk_lt(a, b),
                Op::Geq => ctx.mk_leq(b, a),
                _ => ctx.mk_lt(b, a),
            }
            .into()
        }
        Op::Add => ctx.mk_add(&arith_args(args)?).into(),
        Op::Mul => ctx.mk_mul(&arith_args(args)?).into(),
        Op::Sub => {
            let ts = arith_args(args)?;
            let mut terms = Vec::with_capacity(ts.len());
            for (i, t) in ts.into_iter().enumerate() {
                terms.push(if i == 0 { t } else { ctx.mk_neg(t) });
            }
            ctx.mk_add(&terms).into()
        }
        Op::Neg => match arith_args(args)?.as_slice() {
            [a] => ctx.mk_neg(*a).into(),
            _ => return unsupported("negation with other arity"),
        },
        Op::Div => {
            let (a, b) = two(&arith_args(args)?)?;
            ctx.mk_div(a, b).into()
        }
        Op::Mod | Op::IDiv => {
            let (a, b) = two(&arith_args(args)?)?;
            let r = if op == Op::Mod {
                ctx.mk_mod(a, b, Rounding::Euclid)
            } else {
                ctx.mk_idiv(a, b, Rounding::Euclid)
            };
            r.map_err(|e| Error::Unsupported(format!("{e:?}")))?.into()
        }
        Op::Floor => match arith_args(args)?.as_slice() {
            [a] => ctx.mk_floor(*a).into(),
            _ => return unsupported("floor with other arity"),
        },
        Op::ToReal => match args {
            [a] => *a,
            _ => return unsupported("to_real with other arity"),
        },
        Op::Select | Op::Store => return unsupported("arrays in a model value"),
    })
}

impl<'id, B: Backend> SmtSolver<'id, B> {
    /// The model of the last (satisfiable) check.
    pub(super) fn decode_model(
        &mut self,
        ctx: &mut Context<'id>,
    ) -> Result<Interpretation<'id>, Error> {
        // Symbols the solver has not seen are unconstrained: any value
        // will do, and completion gives them the defaults.
        let mut interp = Interpretation::new_complete();
        let symbols: Vec<_> = self.symbols.iter().map(|(s, f)| (*s, f.clone())).collect();
        for (symbol, fun) in symbols {
            let value = match ctx.typ_symbol(symbol).clone() {
                Typ::Int | Typ::Real => Value::Real(self.numeral(&fun)?),
                Typ::Bool => Value::Bool(self.boolean(&fun)?),
                Typ::Arr => Value::Arr(self.array(&fun)?),
                Typ::Fun(params, result) => {
                    if result == TypFo::Arr || params.contains(&TypFo::Arr) {
                        continue;
                    }
                    Value::Fun(self.function_body(ctx, &fun, &params, result)?)
                }
            };
            interp.insert(ctx, symbol, value)?;
        }
        let by_zero = |s: &mut Self, ctx: &mut Context<'id>, f: Option<B::Fun>, typ| {
            f.map(|f| s.function_body(ctx, &f, &[typ], typ).and_then(arith))
                .transpose()
        };
        let div = by_zero(self, ctx, self.div_by_zero.clone(), TypFo::Real)?;
        let modulo = by_zero(self, ctx, self.mod_by_zero.clone(), TypFo::Int)?;
        interp.set_div_by_zero(ctx, div, modulo)?;
        Ok(interp)
    }

    fn numeral(&mut self, constant: &B::Fun) -> Result<QQ, Error> {
        let t = self.backend.constant_value(constant)?;
        match self.backend.view(&t)? {
            View::Numeral(q) => Ok(q),
            v => Err(Error::Unsupported(format!("numeric value {v:?}"))),
        }
    }

    fn integer(&mut self, t: &B::Term) -> Result<ZZ, Error> {
        match self.backend.view(t)? {
            View::Numeral(q) if q.is_integer() => Ok(q.floor()),
            v => Err(Error::Unsupported(format!("array element {v:?}"))),
        }
    }

    fn array(&mut self, constant: &B::Fun) -> Result<ArrayValue, Error> {
        let view = self.backend.array_value(constant)?;
        let mut value = ArrayValue::constant(self.integer(&view.default)?);
        for (i, v) in &view.stores {
            value.set(self.integer(i)?, self.integer(v)?);
        }
        Ok(value)
    }

    fn boolean(&mut self, constant: &B::Fun) -> Result<bool, Error> {
        let t = self.backend.constant_value(constant)?;
        match self.backend.view(&t)? {
            View::Bool(b) => Ok(b),
            v => Err(Error::Unsupported(format!("Boolean value {v:?}"))),
        }
    }

    /// The constant standing for parameter `index` of type `typ`.
    fn param(&mut self, index: usize, typ: TypFo) -> Result<B::Term, Error> {
        if let Some(t) = self.params.get(&(index, typ)) {
            return Ok(t.clone());
        }
        let name = self.fresh_name(&format!("ark!param{index}"));
        let sort = self.backend.sort(typ);
        let f = self.backend.declare(&name, &[], &sort)?;
        let t = self.backend.apply(&f, &[])?;
        self.params.insert((index, typ), t.clone());
        Ok(t)
    }

    /// The value of `fun` as a body in which variable `i` is parameter `i`
    /// (any value of the result type if the model leaves it unconstrained).
    fn function_body(
        &mut self,
        ctx: &mut Context<'id>,
        fun: &B::Fun,
        params: &[TypFo],
        result: TypFo,
    ) -> Result<Expr<'id>, Error> {
        let mut terms = Vec::with_capacity(params.len());
        for (i, typ) in params.iter().enumerate() {
            terms.push(self.param(i, *typ)?);
        }
        match self.backend.function_value(fun, &terms)? {
            Some(body) => self.decode(ctx, &body, &terms, params),
            None => Ok(match result {
                TypFo::Bool => ctx.mk_false().into(),
                _ => ctx.mk_int(0).into(),
            }),
        }
    }

    /// Translate a model value back, with `params[i]` (of type
    /// `typs[i]`) as variable `i`. Children first, without recursion.
    fn decode(
        &mut self,
        ctx: &mut Context<'id>,
        root: &B::Term,
        params: &[B::Term],
        typs: &[TypFo],
    ) -> Result<Expr<'id>, Error> {
        let mut done: HashMap<B::Term, Expr<'id>> = HashMap::new();
        let mut views: HashMap<B::Term, View<B::Term>> = HashMap::new();
        for (i, (p, typ)) in params.iter().zip(typs).enumerate() {
            let index = u32::try_from(i).map_err(|_| Error::Unsupported("arity".into()))?;
            done.insert(p.clone(), ctx.mk_var(index, *typ));
        }
        let mut stack = vec![(root.clone(), false)];
        while let Some((term, expanded)) = stack.pop() {
            if done.contains_key(&term) {
                continue;
            }
            let view = match views.get(&term) {
                Some(v) => v.clone(),
                None => {
                    let v = self.backend.view(&term)?;
                    views.insert(term.clone(), v.clone());
                    v
                }
            };
            let expr = match view {
                View::Numeral(q) => ctx.mk_real(q).into(),
                View::Bool(true) => ctx.mk_true().into(),
                View::Bool(false) => ctx.mk_false().into(),
                View::App(op, args) => {
                    if !expanded {
                        stack.push((term, true));
                        stack.extend(args.into_iter().map(|a| (a, false)));
                        continue;
                    }
                    let mut decoded = Vec::with_capacity(args.len());
                    for a in &args {
                        match done.get(a) {
                            Some(e) => decoded.push(*e),
                            None => return Err(Error::Backend("model value out of order".into())),
                        }
                    }
                    build(ctx, op, &decoded)?
                }
            };
            done.insert(term, expr);
        }
        match done.get(root) {
            Some(e) => Ok(*e),
            None => Err(Error::Backend("model value not decoded".into())),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::{build, Error, Op};
    use crate::interpretation::{Interpretation, Scalar};
    use crate::num::QQ;
    use crate::syntax::{Context, Expr};

    fn num<'id>(ctx: &mut Context<'id>, s: &str) -> Expr<'id> {
        ctx.mk_real(QQ::of_string(s).unwrap_or_else(QQ::zero))
            .into()
    }

    /// Each operator a model value may use is read back with SMT-LIB's
    /// meaning (on operands that do not divide by zero).
    #[test]
    #[expect(clippy::panic, reason = "test-only code; failures should be loud")]
    fn operators_mean_what_smtlib_says() {
        Context::scope(|mut ctx| {
            let q = |s: &str| QQ::of_string(s).unwrap_or_else(QQ::zero);
            let interp = Interpretation::new();
            let (t, f): (Expr<'_>, Expr<'_>) = (ctx.mk_true().into(), ctx.mk_false().into());
            let cases: Vec<(Op, Vec<&str>, Scalar)> = vec![
                (Op::Add, vec!["1", "2", "3"], Scalar::Real(q("6"))),
                (Op::Sub, vec!["7", "2", "1"], Scalar::Real(q("4"))),
                (Op::Mul, vec!["2", "3"], Scalar::Real(q("6"))),
                (Op::Neg, vec!["3"], Scalar::Real(q("-3"))),
                (Op::Div, vec!["1", "2"], Scalar::Real(q("1/2"))),
                (Op::IDiv, vec!["-7", "2"], Scalar::Real(q("-4"))),
                (Op::IDiv, vec!["-7", "-2"], Scalar::Real(q("4"))),
                (Op::Mod, vec!["-7", "2"], Scalar::Real(q("1"))),
                (Op::Mod, vec!["-7", "-2"], Scalar::Real(q("1"))),
                (Op::Floor, vec!["-1/2"], Scalar::Real(q("-1"))),
                (Op::ToReal, vec!["3"], Scalar::Real(q("3"))),
                (Op::Leq, vec!["2", "2"], Scalar::Bool(true)),
                (Op::Lt, vec!["2", "2"], Scalar::Bool(false)),
                (Op::Geq, vec!["2", "3"], Scalar::Bool(false)),
                (Op::Gt, vec!["3", "2"], Scalar::Bool(true)),
                (Op::Eq, vec!["2", "2"], Scalar::Bool(true)),
            ];
            for (op, args, expected) in cases {
                let args: Vec<_> = args.iter().map(|a| num(&mut ctx, a)).collect();
                let e = build(&mut ctx, op, &args);
                let value = e.map(|e| match e {
                    Expr::ArithTerm(t) => interp.evaluate_term(&ctx, &[], t).map(Scalar::Real),
                    Expr::Formula(f) => interp.evaluate_formula(&ctx, &[], f).map(Scalar::Bool),
                    Expr::ArrTerm(_) => panic!("array result"),
                });
                assert_eq!(value, Ok(Ok(expected)), "{op:?}");
            }
            let one = num(&mut ctx, "1");
            let two = num(&mut ctx, "2");
            let bool_cases: Vec<(Op, Vec<Expr<'_>>, bool)> = vec![
                (Op::And, vec![t, f], false),
                (Op::Or, vec![t, f], true),
                (Op::Not, vec![t], false),
                (Op::Implies, vec![t, f], false),
                (Op::Implies, vec![f, f], true),
                (Op::Eq, vec![t, f], false),
                (Op::Ite, vec![f, t, f], false),
            ];
            for (op, args, expected) in bool_cases {
                let value = build(&mut ctx, op, &args).map(|e| match e {
                    Expr::Formula(g) => interp.evaluate_formula(&ctx, &[], g),
                    _ => panic!("non-Boolean result"),
                });
                assert_eq!(value, Ok(Ok(expected)), "{op:?}");
            }
            let ite = build(&mut ctx, Op::Ite, &[t, one, two]).map(|e| match e {
                Expr::ArithTerm(a) => interp.evaluate_term(&ctx, &[], a),
                _ => panic!("non-numeric result"),
            });
            assert_eq!(ite, Ok(Ok(q("1"))));
            assert!(matches!(
                build(&mut ctx, Op::Select, &[one, two]),
                Err(Error::Unsupported(_))
            ));
        });
    }
}
