//! The [Z3](https://github.com/Z3Prover/z3) backend.
//!
//! Z3's Rust bindings keep one Z3 context per thread, so a [`Z3`] backend
//! (and its terms) must stay on the thread that made it.

use std::rc::Rc;
use std::str::FromStr;

use ::z3 as z3_api;

use z3_api::ast::{Array, Ast, Bool, Dynamic, Int, Real};
use z3_api::{DeclKind, FuncDecl, Model, SortKind};

use super::{ArrayView, Backend, Error, Op, SatResult, SmtSolver, View};
use crate::num::QQ;
use crate::syntax::{Quantifier, TypFo};

/// A [`super::Solver`] using Z3.
pub type Z3Solver<'id> = SmtSolver<'id, Z3>;

impl<'id> Z3Solver<'id> {
    /// A Z3 solver with no assertions.
    #[must_use]
    pub fn new() -> Self {
        Self::with_backend(Z3::default())
    }
}

impl Default for Z3Solver<'_> {
    fn default() -> Self {
        Self::new()
    }
}

/// One Z3 solver, with the model of its last satisfiable check.
#[derive(Debug)]
pub struct Z3 {
    solver: z3_api::Solver,
    model: Option<Model>,
}

impl Default for Z3 {
    fn default() -> Self {
        Self {
            solver: z3_api::Solver::new(),
            model: None,
        }
    }
}

impl Z3 {
    /// The underlying Z3 solver.
    #[must_use]
    pub fn solver(&self) -> &z3_api::Solver {
        &self.solver
    }

    fn model(&self) -> Result<&Model, Error> {
        self.model.as_ref().ok_or(Error::NoModel)
    }
}

fn ill_sorted(what: &str) -> Error {
    Error::Backend(format!("ill-sorted {what}"))
}

fn as_bool(t: &Dynamic) -> Result<Bool, Error> {
    t.as_bool().ok_or_else(|| ill_sorted("Boolean operand"))
}

fn bools(ts: &[Dynamic]) -> Result<Vec<Bool>, Error> {
    ts.iter().map(as_bool).collect()
}

fn ints(ts: &[Dynamic]) -> Result<Vec<Int>, Error> {
    ts.iter()
        .map(|t| t.as_int().ok_or_else(|| ill_sorted("Int operand")))
        .collect()
}

fn reals(ts: &[Dynamic]) -> Result<Vec<Real>, Error> {
    ts.iter()
        .map(|t| t.as_real().ok_or_else(|| ill_sorted("Real operand")))
        .collect()
}

/// Are the operands integers (otherwise, reals)?
fn integral(ts: &[Dynamic]) -> bool {
    ts.first().is_some_and(|t| t.sort_kind() == SortKind::Int)
}

fn one<T: Clone>(ts: &[T]) -> Result<T, Error> {
    match ts {
        [a] => Ok(a.clone()),
        _ => Err(ill_sorted("unary operator application")),
    }
}

fn two<T: Clone>(ts: &[T]) -> Result<(T, T), Error> {
    match ts {
        [a, b] => Ok((a.clone(), b.clone())),
        _ => Err(ill_sorted("binary operator application")),
    }
}

/// Parse a Z3 numeral as printed: `n`, `n.0`, `(- x)`, `(/ x y)`.
fn parse_numeral(s: &str) -> Option<QQ> {
    let s = s.trim();
    if let Some(inner) = s.strip_prefix('(').and_then(|r| r.strip_suffix(')')) {
        let inner = inner.trim();
        if let Some(rest) = inner.strip_prefix('-') {
            return parse_numeral(rest).map(|q| -q);
        }
        let rest = inner.strip_prefix('/')?.trim();
        // The operands are atoms or parenthesised; split after the first.
        let split = if rest.starts_with('(') {
            let mut depth = 0;
            rest.char_indices()
                .find(|(_, c)| {
                    depth += match c {
                        '(' => 1,
                        ')' => -1,
                        _ => 0,
                    };
                    depth == 0
                })
                .map(|(i, _)| i + 1)?
        } else {
            rest.find(' ')?
        };
        let (a, b) = rest.split_at(split);
        let (a, b) = (parse_numeral(a)?, parse_numeral(b)?);
        if b.is_zero() {
            return None;
        }
        return Some(a * b.inverse());
    }
    let integral = s.strip_suffix(".0").unwrap_or(s);
    QQ::of_string(integral)
}

impl Backend for Z3 {
    type Term = Dynamic;
    type Sort = z3_api::Sort;
    /// Shared, as Z3's declarations cannot be cloned.
    type Fun = Rc<FuncDecl>;

    fn sort(&mut self, typ: TypFo) -> Self::Sort {
        match typ {
            TypFo::Int => z3_api::Sort::int(),
            TypFo::Real => z3_api::Sort::real(),
            TypFo::Bool => z3_api::Sort::bool(),
            TypFo::Arr => z3_api::Sort::array(&z3_api::Sort::int(), &z3_api::Sort::int()),
        }
    }

    fn declare(
        &mut self,
        name: &str,
        params: &[Self::Sort],
        result: &Self::Sort,
    ) -> Result<Self::Fun, Error> {
        let params: Vec<&z3_api::Sort> = params.iter().collect();
        Ok(Rc::new(FuncDecl::new(name, &params, result)))
    }

    fn apply(&mut self, fun: &Self::Fun, args: &[Self::Term]) -> Result<Self::Term, Error> {
        let args: Vec<&dyn Ast> = args.iter().map(|a| a as &dyn Ast).collect();
        Ok(fun.apply(&args))
    }

    fn bound_var(&mut self, name: &str, sort: &Self::Sort) -> Result<Self::Term, Error> {
        Ok(Dynamic::new_const(name, sort))
    }

    fn boolean(&mut self, value: bool) -> Result<Self::Term, Error> {
        Ok(Dynamic::from_ast(&Bool::from_bool(value)))
    }

    fn numeral(&mut self, value: &QQ, int: bool) -> Result<Self::Term, Error> {
        let (num, den) = (
            value.numerator().to_string(),
            value.denominator().to_string(),
        );
        let term = if int {
            Int::from_str(&num).ok().map(|i| Dynamic::from_ast(&i))
        } else {
            Real::from_rational_str(&num, &den).map(|r| Dynamic::from_ast(&r))
        };
        term.ok_or_else(|| Error::Backend(format!("cannot make numeral {value}")))
    }

    fn op(&mut self, op: Op, args: &[Self::Term]) -> Result<Self::Term, Error> {
        let d = |a: &dyn Ast| Dynamic::from_ast(a);
        Ok(match op {
            Op::And => d(&Bool::and(&bools(args)?)),
            Op::Or => d(&Bool::or(&bools(args)?)),
            Op::Not => d(&one(&bools(args)?)?.not()),
            Op::Implies => {
                let (a, b) = two(&bools(args)?)?;
                d(&a.implies(&b))
            }
            Op::Ite => match args {
                [c, t, e] => as_bool(c)?.ite(t, e),
                _ => return Err(ill_sorted("if-then-else")),
            },
            Op::Eq => {
                let (a, b) = two(args)?;
                d(&Ast::eq(&a, b))
            }
            Op::Leq | Op::Lt | Op::Geq | Op::Gt if integral(args) => {
                let (a, b) = two(&ints(args)?)?;
                d(&match op {
                    Op::Leq => a.le(&b),
                    Op::Lt => a.lt(&b),
                    Op::Geq => a.ge(&b),
                    _ => a.gt(&b),
                })
            }
            Op::Leq | Op::Lt | Op::Geq | Op::Gt => {
                let (a, b) = two(&reals(args)?)?;
                d(&match op {
                    Op::Leq => a.le(&b),
                    Op::Lt => a.lt(&b),
                    Op::Geq => a.ge(&b),
                    _ => a.gt(&b),
                })
            }
            Op::Add | Op::Mul | Op::Sub if integral(args) => {
                let xs = ints(args)?;
                d(&match op {
                    Op::Add => Int::add(&xs),
                    Op::Mul => Int::mul(&xs),
                    _ => Int::sub(&xs),
                })
            }
            Op::Add | Op::Mul | Op::Sub => {
                let xs = reals(args)?;
                d(&match op {
                    Op::Add => Real::add(&xs),
                    Op::Mul => Real::mul(&xs),
                    _ => Real::sub(&xs),
                })
            }
            Op::Neg if integral(args) => d(&one(&ints(args)?)?.unary_minus()),
            Op::Neg => d(&one(&reals(args)?)?.unary_minus()),
            Op::Div => {
                let (a, b) = two(&reals(args)?)?;
                d(&(a / b))
            }
            Op::Mod => {
                let (a, b) = two(&ints(args)?)?;
                d(&a.modulo(&b))
            }
            Op::IDiv => {
                let (a, b) = two(&ints(args)?)?;
                d(&(a / b))
            }
            Op::Floor => d(&one(&reals(args)?)?.to_int()),
            Op::ToReal => d(&one(&ints(args)?)?.to_real()),
            Op::Select => match args {
                [a, i] => a.as_array().ok_or_else(|| ill_sorted("select"))?.select(i),
                _ => return Err(ill_sorted("select")),
            },
            Op::Store => match args {
                [a, i, v] => {
                    let a: Array = a.as_array().ok_or_else(|| ill_sorted("store"))?;
                    d(&a.store(i, v))
                }
                _ => return Err(ill_sorted("store")),
            },
        })
    }

    fn quantify(
        &mut self,
        quantifier: Quantifier,
        var: &Self::Term,
        body: &Self::Term,
    ) -> Result<Self::Term, Error> {
        let body = as_bool(body)?;
        let bound: [&dyn Ast; 1] = [var];
        Ok(Dynamic::from_ast(&match quantifier {
            Quantifier::Exists => z3_api::ast::exists_const(&bound, &[], &body),
            Quantifier::Forall => z3_api::ast::forall_const(&bound, &[], &body),
        }))
    }

    fn assert(&mut self, formula: &Self::Term) -> Result<(), Error> {
        self.solver.assert(as_bool(formula)?);
        Ok(())
    }

    fn push(&mut self) -> Result<(), Error> {
        self.model = None;
        self.solver.push();
        Ok(())
    }

    fn pop(&mut self, n: u32) -> Result<(), Error> {
        self.model = None;
        self.solver
            .pop(n)
            .map_err(|e| Error::Backend(e.to_string()))
    }

    fn reset(&mut self) -> Result<(), Error> {
        self.model = None;
        self.solver.reset();
        Ok(())
    }

    fn check(&mut self, assumptions: &[Self::Term]) -> Result<SatResult, Error> {
        self.model = None;
        let result = if assumptions.is_empty() {
            self.solver.check()
        } else {
            self.solver.check_assumptions(&bools(assumptions)?)
        };
        Ok(match result {
            z3_api::SatResult::Sat => {
                self.model = self.solver.get_model();
                SatResult::Sat
            }
            z3_api::SatResult::Unsat => SatResult::Unsat,
            z3_api::SatResult::Unknown => SatResult::Unknown,
        })
    }

    fn unsat_core(&mut self) -> Result<Vec<Self::Term>, Error> {
        Ok(self
            .solver
            .get_unsat_core()
            .iter()
            .map(|b| Dynamic::from_ast(b))
            .collect())
    }

    fn reason_unknown(&mut self) -> Option<String> {
        self.solver.get_reason_unknown()
    }

    fn set_timeout(&mut self, millis: Option<u32>) -> Result<(), Error> {
        let mut params = z3_api::Params::new();
        params.set_u32("timeout", millis.unwrap_or(u32::MAX));
        self.solver
            .set_params(&params)
            .map_err(|e| Error::Backend(e.to_string()))
    }

    fn constant_value(&mut self, constant: &Self::Fun) -> Result<Self::Term, Error> {
        let c = constant.apply(&[]);
        self.model()?
            .eval(&c, true)
            .ok_or_else(|| Error::Backend(format!("no value for {}", constant.name())))
    }

    fn array_value(&mut self, constant: &Self::Fun) -> Result<ArrayView<Self::Term>, Error> {
        let unsupported = |t: &Dynamic| Error::Unsupported(format!("Z3 array value {t}"));
        let model = self.model()?;
        let mut t = model
            .eval(&constant.apply(&[]), true)
            .ok_or_else(|| Error::Backend(format!("no value for {}", constant.name())))?;
        // Stores from the outside in, then the base they are applied to.
        let mut outer = Vec::new();
        let (default, mut stores) = loop {
            let arr = t.as_array().ok_or_else(|| unsupported(&t))?;
            if arr.is_const_array() {
                let default = t.children().into_iter().next();
                break (default.ok_or_else(|| unsupported(&t))?, Vec::new());
            }
            if let Some(f) = arr.as_array_func_decl() {
                // A function table: its entries, and its else value.
                let interp = model.get_func_interp(&f).ok_or_else(|| unsupported(&t))?;
                let mut entries = Vec::new();
                for entry in interp.get_entries() {
                    let index = entry.get_args().into_iter().next();
                    entries.push((index.ok_or_else(|| unsupported(&t))?, entry.get_value()));
                }
                break (interp.get_else().ok_or_else(|| unsupported(&t))?, entries);
            }
            let kind = t.safe_decl().map(|d| d.kind());
            match (kind, t.children().as_slice()) {
                (Ok(DeclKind::Store), [a, i, v]) => {
                    outer.push((i.clone(), v.clone()));
                    t = a.clone();
                }
                _ => return Err(unsupported(&t)),
            }
        };
        stores.extend(outer.into_iter().rev());
        Ok(ArrayView { default, stores })
    }

    fn function_value(
        &mut self,
        fun: &Self::Fun,
        params: &[Self::Term],
    ) -> Result<Option<Self::Term>, Error> {
        let model = self.model()?;
        if !model.has_interp(fun) {
            return Ok(None);
        }
        let args: Vec<&dyn Ast> = params.iter().map(|a| a as &dyn Ast).collect();
        let body = model
            .eval(&fun.apply(&args), false)
            .ok_or_else(|| Error::Backend(format!("no value for {}", fun.name())))?;
        Ok(Some(body))
    }

    fn view(&mut self, term: &Self::Term) -> Result<View<Self::Term>, Error> {
        let unsupported = || Error::Unsupported(format!("Z3 term {term}"));
        let decl = term.safe_decl().map_err(|_| unsupported())?;
        let op = match decl.kind() {
            DeclKind::True => return Ok(View::Bool(true)),
            DeclKind::False => return Ok(View::Bool(false)),
            DeclKind::Anum => {
                return parse_numeral(&term.to_string())
                    .map(View::Numeral)
                    .ok_or_else(unsupported)
            }
            DeclKind::And => Op::And,
            DeclKind::Or => Op::Or,
            DeclKind::Not => Op::Not,
            DeclKind::Implies => Op::Implies,
            DeclKind::Ite => Op::Ite,
            DeclKind::Eq | DeclKind::Iff => Op::Eq,
            DeclKind::Le => Op::Leq,
            DeclKind::Lt => Op::Lt,
            DeclKind::Ge => Op::Geq,
            DeclKind::Gt => Op::Gt,
            DeclKind::Add => Op::Add,
            DeclKind::Sub => Op::Sub,
            DeclKind::Mul => Op::Mul,
            DeclKind::Uminus => Op::Neg,
            DeclKind::Div => Op::Div,
            DeclKind::Idiv => Op::IDiv,
            DeclKind::Mod => Op::Mod,
            DeclKind::ToReal => Op::ToReal,
            DeclKind::ToInt => Op::Floor,
            _ => return Err(unsupported()),
        };
        Ok(View::App(op, term.children()))
    }
}

#[cfg(test)]
mod tests {
    use super::parse_numeral;
    use crate::num::QQ;

    #[test]
    fn numerals_parse() {
        let q = |s: &str| QQ::of_string(s);
        assert_eq!(parse_numeral("3"), q("3"));
        assert_eq!(parse_numeral("7.0"), q("7"));
        assert_eq!(parse_numeral("(- 3)"), q("-3"));
        assert_eq!(parse_numeral("(/ 1.0 2.0)"), q("1/2"));
        assert_eq!(parse_numeral("(- (/ 5.0 3.0))"), q("-5/3"));
        assert_eq!(parse_numeral("(/ (- 5.0) 3.0)"), q("-5/3"));
        assert_eq!(parse_numeral("(root-obj (+ (^ x 2) (- 2)) 1)"), None);
    }
}
