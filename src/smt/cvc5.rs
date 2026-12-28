//! The [cvc5](https://cvc5.github.io/) backend.

use cvc5_api::{Kind, Sort, Term, TermManager};

use super::{ArrayView, Backend, Error, Op, SatResult, SmtSolver, View};
use crate::num::QQ;
use crate::syntax::{Quantifier, TypFo};

use ::cvc5 as cvc5_api;

/// A [`super::Solver`] using cvc5.
pub type Cvc5Solver<'id> = SmtSolver<'id, Cvc5>;

impl<'id> Cvc5Solver<'id> {
    /// A cvc5 solver with no assertions.
    ///
    /// # Errors
    ///
    /// Returns [`Error::Backend`] if cvc5 rejects an option of its
    /// configuration (see [`Cvc5::new`]).
    pub fn new() -> Result<Self, Error> {
        Ok(Self::with_backend(Cvc5::new()?))
    }
}

/// One cvc5 solver and its term manager.
///
/// A check that answers `Unknown` (out of time, say) can leave cvc5's
/// incremental state corrupt: with cvc5 1.4.0, a later check may crash
/// (a null dereference in its SAT solver's theory propagation). So the
/// backend keeps the assertions of each scope, and after an `Unknown`
/// replaces the solver with a fresh one (over the same terms) holding the
/// same assertions and scopes before using it again.
pub struct Cvc5 {
    // Declared before the term manager, so that it is dropped first.
    solver: cvc5_api::Solver,
    tm: TermManager,
    /// The answer of the last check, for [`Backend::reason_unknown`].
    last: Option<cvc5_api::SmtResult>,
    /// The assertions of each scope, outermost first.
    scopes: Vec<Vec<Term>>,
    /// The time limit, as cvc5's `tlimit-per` option.
    timeout: String,
    /// The last check answered `Unknown`: replace the solver before use.
    stale: bool,
}

impl std::fmt::Debug for Cvc5 {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Cvc5").finish_non_exhaustive()
    }
}

fn backend(e: impl std::fmt::Display) -> Error {
    Error::Backend(e.to_string())
}

impl Cvc5 {
    /// A cvc5 solver with no assertions, producing models and unsat cores
    /// of assumptions.
    ///
    /// # Errors
    ///
    /// Returns [`Error::Backend`] if cvc5 rejects an option of this
    /// configuration (incremental solving, models, unsat assumptions and
    /// the time limit).
    pub fn new() -> Result<Self, Error> {
        let tm = TermManager::new();
        let timeout = "0".to_string();
        let solver = configured(&tm, &timeout)?;
        Ok(Self {
            solver,
            tm,
            last: None,
            scopes: vec![Vec::new()],
            timeout,
            stale: false,
        })
    }

    /// The underlying cvc5 solver. Assertions and scopes made through it
    /// directly are lost if the backend replaces the solver after an
    /// `Unknown` answer. If the last check answered `Unknown`, the solver
    /// is replaced first.
    ///
    /// # Errors
    ///
    /// Returns [`Error::Backend`] if replacing the solver fails: cvc5
    /// rejects the configuration, or a scope or assertion of the old
    /// solver.
    pub fn solver(&mut self) -> Result<&mut cvc5_api::Solver, Error> {
        self.ready()
    }

    /// The solver, replaced first if the last check answered `Unknown`.
    fn ready(&mut self) -> Result<&mut cvc5_api::Solver, Error> {
        if self.stale {
            let mut solver = configured(&self.tm, &self.timeout)?;
            for (depth, scope) in self.scopes.iter().enumerate() {
                if depth > 0 {
                    solver.push(1).map_err(backend)?;
                }
                for formula in scope {
                    solver.assert_formula(formula.clone()).map_err(backend)?;
                }
            }
            self.solver = solver;
            self.stale = false;
        }
        Ok(&mut self.solver)
    }
}

/// A cvc5 solver over `tm`, producing models and unsat cores of
/// assumptions, with the time limit `timeout` (`tlimit-per`).
fn configured(tm: &TermManager, timeout: &str) -> Result<cvc5_api::Solver, Error> {
    let mut solver = cvc5_api::Solver::new(tm);
    for (option, value) in [
        ("incremental", "true"),
        ("produce-models", "true"),
        ("produce-unsat-assumptions", "true"),
        ("tlimit-per", timeout),
    ] {
        solver.set_option(option, value).map_err(backend)?;
    }
    Ok(solver)
}

/// For tests, which need `Default`; panics if cvc5 cannot be configured.
#[cfg(test)]
impl Default for Cvc5 {
    fn default() -> Self {
        #[expect(clippy::expect_used, reason = "test-only constructor")]
        Self::new().expect("cvc5 configuration")
    }
}

impl Backend for Cvc5 {
    type Term = Term;
    type Sort = Sort;
    type Fun = Term;

    fn sort(&mut self, typ: TypFo) -> Self::Sort {
        match typ {
            TypFo::Int => self.tm.integer_sort(),
            TypFo::Real => self.tm.real_sort(),
            TypFo::Bool => self.tm.boolean_sort(),
            TypFo::Arr => {
                let int = self.tm.integer_sort();
                match self.tm.mk_array_sort(int.clone(), int.clone()) {
                    Ok(s) => s,
                    // Arrays of integers always exist; fall back to keep the
                    // signature infallible.
                    Err(_) => int,
                }
            }
        }
    }

    fn declare(
        &mut self,
        name: &str,
        params: &[Self::Sort],
        result: &Self::Sort,
    ) -> Result<Self::Fun, Error> {
        let sort = if params.is_empty() {
            result.clone()
        } else {
            self.tm
                .mk_fun_sort(params, result.clone())
                .map_err(backend)?
        };
        self.tm.mk_const(sort, name).map_err(backend)
    }

    fn apply(&mut self, fun: &Self::Fun, args: &[Self::Term]) -> Result<Self::Term, Error> {
        if args.is_empty() {
            return Ok(fun.clone());
        }
        let mut children = Vec::with_capacity(args.len() + 1);
        children.push(fun.clone());
        children.extend(args.iter().cloned());
        self.tm.mk_term(Kind::ApplyUf, &children).map_err(backend)
    }

    fn bound_var(&mut self, name: &str, sort: &Self::Sort) -> Result<Self::Term, Error> {
        self.tm.mk_var(sort.clone(), name).map_err(backend)
    }

    fn boolean(&mut self, value: bool) -> Result<Self::Term, Error> {
        Ok(self.tm.mk_boolean(value))
    }

    fn numeral(&mut self, value: &QQ, int: bool) -> Result<Self::Term, Error> {
        if int {
            self.tm
                .mk_integer_from_str(&value.numerator().to_string())
                .map_err(backend)
        } else {
            self.tm
                .mk_real_from_str(&value.to_string())
                .map_err(backend)
        }
    }

    fn op(&mut self, op: Op, args: &[Self::Term]) -> Result<Self::Term, Error> {
        let kind = match op {
            Op::And => Kind::And,
            Op::Or => Kind::Or,
            Op::Not => Kind::Not,
            Op::Implies => Kind::Implies,
            Op::Ite => Kind::Ite,
            Op::Eq => Kind::Equal,
            Op::Leq => Kind::Leq,
            Op::Lt => Kind::Lt,
            Op::Geq => Kind::Geq,
            Op::Gt => Kind::Gt,
            Op::Add => Kind::Add,
            Op::Mul => Kind::Mult,
            Op::Sub => Kind::Sub,
            Op::Neg => Kind::Neg,
            Op::Div => Kind::Division,
            Op::Mod => Kind::IntsModulus,
            Op::IDiv => Kind::IntsDivision,
            Op::Floor => Kind::ToInteger,
            Op::ToReal => Kind::ToReal,
            Op::Select => Kind::Select,
            Op::Store => Kind::Store,
        };
        self.tm.mk_term(kind, args).map_err(backend)
    }

    fn quantify(
        &mut self,
        quantifier: Quantifier,
        var: &Self::Term,
        body: &Self::Term,
    ) -> Result<Self::Term, Error> {
        let vars = self
            .tm
            .mk_term(Kind::VariableList, std::slice::from_ref(var))
            .map_err(backend)?;
        let kind = match quantifier {
            Quantifier::Exists => Kind::Exists,
            Quantifier::Forall => Kind::Forall,
        };
        self.tm
            .mk_term(kind, &[vars, body.clone()])
            .map_err(backend)
    }

    fn assert(&mut self, formula: &Self::Term) -> Result<(), Error> {
        self.ready()?
            .assert_formula(formula.clone())
            .map_err(backend)?;
        if let Some(scope) = self.scopes.last_mut() {
            scope.push(formula.clone());
        }
        Ok(())
    }

    fn push(&mut self) -> Result<(), Error> {
        self.ready()?.push(1).map_err(backend)?;
        self.scopes.push(Vec::new());
        Ok(())
    }

    fn pop(&mut self, n: u32) -> Result<(), Error> {
        self.ready()?.pop(n).map_err(backend)?;
        let depth = self.scopes.len().saturating_sub(n as usize).max(1);
        self.scopes.truncate(depth);
        Ok(())
    }

    fn reset(&mut self) -> Result<(), Error> {
        self.ready()?.reset_assertions();
        self.scopes = vec![Vec::new()];
        Ok(())
    }

    fn check(&mut self, assumptions: &[Self::Term]) -> Result<SatResult, Error> {
        let solver = self.ready()?;
        let result = if assumptions.is_empty() {
            solver.check_sat()
        } else {
            solver.check_sat_assuming(assumptions)
        }
        .map_err(backend)?;
        let answer = if result.is_sat() {
            SatResult::Sat
        } else if result.is_unsat() {
            SatResult::Unsat
        } else {
            SatResult::Unknown
        };
        self.stale = answer == SatResult::Unknown;
        self.last = Some(result);
        Ok(answer)
    }

    fn unsat_core(&mut self) -> Result<Vec<Self::Term>, Error> {
        self.ready()?.get_unsat_assumptions().map_err(backend)
    }

    fn reason_unknown(&mut self) -> Option<String> {
        self.last
            .as_ref()
            .map(|r| format!("{:?}", r.unknown_explanation()))
    }

    fn set_timeout(&mut self, millis: Option<u32>) -> Result<(), Error> {
        self.timeout = millis.map_or_else(|| "0".to_string(), |m| m.to_string());
        let timeout = self.timeout.clone();
        self.ready()?
            .set_option("tlimit-per", &timeout)
            .map_err(backend)
    }

    fn constant_value(&mut self, constant: &Self::Fun) -> Result<Self::Term, Error> {
        self.ready()?.get_value(constant.clone()).map_err(backend)
    }

    fn array_value(&mut self, constant: &Self::Fun) -> Result<ArrayView<Self::Term>, Error> {
        let mut t = self.ready()?.get_value(constant.clone()).map_err(backend)?;
        // Stores from the outside in, down to a constant array.
        let mut outer = Vec::new();
        loop {
            match t.kind() {
                Kind::Store if t.num_children() == 3 => {
                    outer.push((t.child(1).map_err(backend)?, t.child(2).map_err(backend)?));
                    t = t.child(0).map_err(backend)?;
                }
                Kind::ConstArray => {
                    let default = t.const_array_base().map_err(backend)?;
                    outer.reverse();
                    return Ok(ArrayView {
                        default,
                        stores: outer,
                    });
                }
                _ => return Err(Error::Unsupported(format!("cvc5 array value {t}"))),
            }
        }
    }

    fn function_value(
        &mut self,
        fun: &Self::Fun,
        params: &[Self::Term],
    ) -> Result<Option<Self::Term>, Error> {
        let lambda = self.ready()?.get_value(fun.clone()).map_err(backend)?;
        if lambda.kind() != Kind::Lambda {
            return Err(Error::Unsupported(format!("cvc5 function value {lambda}")));
        }
        let vars = lambda.child(0).map_err(backend)?;
        let body = lambda.child(1).map_err(backend)?;
        let mut bound = Vec::with_capacity(vars.num_children());
        for i in 0..vars.num_children() {
            bound.push(vars.child(i).map_err(backend)?);
        }
        if bound.len() != params.len() {
            return Err(Error::Backend("function value of the wrong arity".into()));
        }
        body.substitute_terms(&bound, params)
            .map(Some)
            .map_err(backend)
    }

    fn view(&mut self, term: &Self::Term) -> Result<View<Self::Term>, Error> {
        let unsupported = || Error::Unsupported(format!("cvc5 term {term}"));
        let op = match term.kind() {
            Kind::ConstBoolean => return term.boolean_value().map(View::Bool).map_err(backend),
            Kind::ConstRational | Kind::ConstInteger => {
                let s = if term.kind() == Kind::ConstInteger {
                    term.integer_value()
                } else {
                    term.real_value()
                }
                .map_err(backend)?;
                return QQ::of_string(&s).map(View::Numeral).ok_or_else(unsupported);
            }
            Kind::And => Op::And,
            Kind::Or => Op::Or,
            Kind::Not => Op::Not,
            Kind::Implies => Op::Implies,
            Kind::Ite => Op::Ite,
            Kind::Equal => Op::Eq,
            Kind::Leq => Op::Leq,
            Kind::Lt => Op::Lt,
            Kind::Geq => Op::Geq,
            Kind::Gt => Op::Gt,
            Kind::Add => Op::Add,
            Kind::Sub => Op::Sub,
            Kind::Mult => Op::Mul,
            Kind::Neg => Op::Neg,
            // The total variants (which divide by zero as 0) are not ours.
            Kind::Division => Op::Div,
            Kind::IntsDivision => Op::IDiv,
            Kind::IntsModulus => Op::Mod,
            Kind::ToInteger => Op::Floor,
            Kind::ToReal => Op::ToReal,
            _ => return Err(unsupported()),
        };
        let mut children = Vec::with_capacity(term.num_children());
        for i in 0..term.num_children() {
            children.push(term.child(i).map_err(backend)?);
        }
        Ok(View::App(op, children))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// After an `Unknown`, the backend replaces the solver; the new one has
    /// the same assertions, scopes and time limit. (Marked stale directly:
    /// whether a real check runs out of time is up to the machine.)
    #[test]
    fn replacing_the_solver_keeps_assertions_and_scopes() -> Result<(), Error> {
        let mut b = Cvc5::new()?;
        b.set_timeout(Some(1_000))?;
        let int = b.sort(TypFo::Int);
        let x = b.declare("x", &[], &int)?;
        let x = b.apply(&x, &[])?;
        let zero = b.numeral(&QQ::zero(), true)?;
        let nonnegative = b.op(Op::Leq, &[zero.clone(), x.clone()])?;
        let negative = b.op(Op::Lt, &[x, zero])?;
        b.assert(&nonnegative)?;
        b.push()?;
        b.assert(&negative)?;
        b.stale = true;
        assert_eq!(b.check(&[])?, SatResult::Unsat, "both scopes are kept");
        b.pop(1)?;
        b.stale = true;
        assert_eq!(b.check(&[])?, SatResult::Sat, "the inner scope was popped");
        b.stale = true;
        assert_eq!(
            b.check(&[negative])?,
            SatResult::Unsat,
            "the outer scope is kept"
        );
        b.stale = true;
        let options = b.ready()?.get_option("tlimit-per").map_err(backend)?;
        assert_eq!(options, "1000");
        Ok(())
    }
}
