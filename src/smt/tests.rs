//! Properties every backend must satisfy, instantiated for each enabled
//! backend.
//!
//! The reference evaluator interprets division by zero as 0, which is one
//! of the solver's allowed choices; so a formula true in a reference model
//! is satisfiable, but a satisfiable formula need not be true in any
//! reference model.

use proptest::prelude::*;

use super::simplify::{simplify_conjunction, simplify_dda};
use super::{entails, equiv, Backend, Error, SatResult, SmtSolver, Solver, Validity};
use crate::interpretation::{Interpretation, Value};
use crate::num::QQ;

use crate::syntax::testing::{as_formula, Fixture, FormulaR, ModelR, Val};
use crate::syntax::transform::{miniscope, prenex};
use crate::syntax::{Expr, Formula, Typ, TypFo};

/// Milliseconds a check may take before answering `Unknown`.
const TIMEOUT: u32 = 2_000;

/// Milliseconds each check of a simplification may take: simplifications
/// check every leaf, and keep the leaves a check cannot decide, so a short
/// limit bounds a case's time without making the property any weaker.
const LEAF_TIMEOUT: u32 = 250;

fn solver<'id, B: Backend + Default>() -> Result<SmtSolver<'id, B>, TestCaseError> {
    solver_with_timeout(TIMEOUT)
}

fn solver_with_timeout<'id, B: Backend + Default>(
    millis: u32,
) -> Result<SmtSolver<'id, B>, TestCaseError> {
    let mut s = SmtSolver::with_backend(B::default());
    s.set_timeout(Some(millis)).map_err(fail)?;
    Ok(s)
}

#[expect(clippy::needless_pass_by_value, reason = "used as `map_err(fail)`")]
fn fail(e: Error) -> TestCaseError {
    TestCaseError::fail(format!("solver error: {e}"))
}

/// The model of the last check, skipping the case when it has a value our
/// syntax cannot express (an irrational number, which nonlinear constraints
/// can force even on division by zero).
fn model_of<'id, B: Backend>(
    s: &mut SmtSolver<'id, B>,
    fx: &mut Fixture<'id>,
) -> Result<Interpretation<'id>, TestCaseError> {
    match s.model(&mut fx.ctx) {
        Ok(m) => Ok(m),
        Err(Error::Unsupported(what)) => Err(TestCaseError::reject(what)),
        Err(e) => Err(fail(e)),
    }
}

/// Does `interp` satisfy every formula in `fs`?
fn satisfies<'id>(
    fx: &Fixture<'id>,
    interp: &Interpretation<'id>,
    fs: &[Formula<'id>],
) -> Result<bool, TestCaseError> {
    for f in fs {
        let holds = interp
            .evaluate_formula(&fx.ctx, &[], *f)
            .map_err(|e| TestCaseError::fail(format!("model does not evaluate: {e:?}")))?;
        if !holds {
            return Ok(false);
        }
    }
    Ok(true)
}

/// Formulas fixing every fixture constant and closed variable to its value
/// in `m` (arrays only at indices -4 to 4), all true in `m`.
fn pin<'id>(fx: &mut Fixture<'id>, m: &ModelR) -> Vec<Formula<'id>> {
    let model = fx.model(m);
    let mut pins = Vec::new();
    for (s, q) in &model.consts {
        let c = fx.arith_const(*s);
        let v = fx.ctx.mk_real(q.clone());
        pins.push(fx.ctx.mk_eq(c, v));
    }
    for (s, b) in &model.props {
        let c = as_formula(fx.constant(*s));
        pins.push(if *b { c } else { fx.ctx.mk_not(c) });
    }
    // There are no array literals, and pinning a whole array takes a
    // quantifier, which makes checks slow; so arrays are pinned at the
    // indices generated terms usually reach.
    for (s, a) in &model.arrays {
        let Expr::ArrTerm(arr) = fx.constant(*s) else {
            continue;
        };
        for k in -4..=4 {
            let index = fx.ctx.mk_int(k);
            let Ok(selected) = fx.ctx.mk_select(arr, index) else {
                continue;
            };
            let element = fx.ctx.mk_real(a.get(&QQ::of_i64(k)));
            pins.push(fx.ctx.mk_eq(selected, element));
        }
    }
    for (i, v) in m.free.iter().enumerate() {
        let Some(sym) = fx.ctx.get_named_symbol(&format!("v{i}")) else {
            continue;
        };
        let c = fx.constant(sym);
        pins.push(match (c, v) {
            (Expr::ArithTerm(t), Val::Num(q)) => {
                let q = fx.ctx.mk_real(q.clone());
                fx.ctx.mk_eq(t, q)
            }
            (Expr::Formula(f), Val::Bool(true)) => f,
            (Expr::Formula(f), Val::Bool(false)) => fx.ctx.mk_not(f),
            _ => continue,
        });
    }
    pins
}

/// A model of a satisfiable formula satisfies it; an unsatisfiable formula
/// is false in every reference model; a formula true in the reference model
/// `m` is satisfiable.
pub(super) fn models_satisfy<B: Backend + Default>(
    phi: &FormulaR,
    m: &ModelR,
) -> Result<(), TestCaseError> {
    crate::syntax::testing::with_fixture(|fx| {
        let open = fx.formula(phi);
        let closed = fx.close(open);
        let mut s = solver::<B>()?;
        s.add(&fx.ctx, &[closed]).map_err(fail)?;
        let result = s.check(&fx.ctx, &[]).map_err(fail)?;
        let holds = fx.holds(&fx.model(m), open);
        match result {
            SatResult::Sat => {
                let interp = model_of(&mut s, fx)?;
                prop_assert!(satisfies(fx, &interp, &[closed])?);
            }
            SatResult::Unsat => prop_assert!(!holds),
            SatResult::Unknown => {}
        }
        Ok(())
    })
}

/// Fixing every constant to its value in `m` decides the formula as the
/// reference evaluator does, where they agree on division by zero. The
/// values are substituted (except arrays', which are pinned), so the
/// solver decides a ground formula: nonlinear arithmetic included, without
/// search.
pub(super) fn pinned_formulas_agree<B: Backend + Default>(
    phi: &FormulaR,
    m: &ModelR,
) -> Result<(), TestCaseError> {
    crate::syntax::testing::with_fixture(|fx| {
        let open = fx.formula(phi);
        let ground = ground(fx, m, open)?;
        let pins = pin(fx, m);
        let mut s = solver::<B>()?;
        s.add(&fx.ctx, &pins).map_err(fail)?;
        let holds = fx.holds(&fx.model(m), open);
        let result = s.check(&fx.ctx, &[ground]).map_err(fail)?;
        if holds {
            prop_assert_ne!(result, SatResult::Unsat);
        }
        if result == SatResult::Sat {
            let interp = model_of(&mut s, fx)?;
            prop_assert!(satisfies(fx, &interp, &pins)?);
            prop_assert!(satisfies(fx, &interp, &[ground])?);
        }
        Ok(())
    })
}

/// `f` at the values of `m`: free variables, and constants other than
/// arrays, replaced by their values.
fn ground<'id>(
    fx: &mut Fixture<'id>,
    m: &ModelR,
    f: Formula<'id>,
) -> Result<Formula<'id>, TestCaseError> {
    let f = fx.at_free_values(m, f);
    let model = fx.model(m);
    let mut values = Interpretation::new();
    let scalars = model
        .consts
        .iter()
        .map(|(s, q)| (*s, Value::Real(q.clone())))
        .chain(model.props.iter().map(|(s, b)| (*s, Value::Bool(*b))));
    for (s, v) in scalars {
        values
            .insert(&fx.ctx, s, v)
            .map_err(|e| TestCaseError::fail(format!("{e}")))?;
    }
    match values.substitute(&mut fx.ctx, f.into()) {
        Expr::Formula(g) => Ok(g),
        _ => Err(TestCaseError::fail("substitution changed the sort")),
    }
}

/// Assumptions hold in the model of a satisfiable check, and the core of
/// an unsatisfiable one is a subset of them that is itself unsatisfiable.
pub(super) fn assumptions_and_cores<B: Backend + Default>(
    asserted: &FormulaR,
    assumed: &[FormulaR],
) -> Result<(), TestCaseError> {
    crate::syntax::testing::with_fixture(|fx| {
        let a = fx.formula(asserted);
        let a = fx.close(a);
        let mut bs = Vec::new();
        for b in assumed {
            let b = fx.formula(b);
            bs.push(fx.close(b));
        }
        let mut s = solver::<B>()?;
        s.add(&fx.ctx, &[a]).map_err(fail)?;
        match s.check(&fx.ctx, &bs).map_err(fail)? {
            SatResult::Sat => {
                let interp = model_of(&mut s, fx)?;
                prop_assert!(satisfies(fx, &interp, &[a])?);
                prop_assert!(satisfies(fx, &interp, &bs)?);
                prop_assert_eq!(s.unsat_core(), Err(Error::NoCore));
            }
            SatResult::Unsat => {
                let core = s.unsat_core().map_err(fail)?;
                prop_assert!(core.iter().all(|c| bs.contains(c)));
                let again = s.check(&fx.ctx, &core).map_err(fail)?;
                prop_assert_ne!(again, SatResult::Sat);
                // Assumptions are not asserted: without them, the answer is
                // that of the assertions alone.
                let alone = s.check(&fx.ctx, &[]).map_err(fail)?;
                let mut fresh = solver::<B>()?;
                fresh.add(&fx.ctx, &[a]).map_err(fail)?;
                let expected = fresh.check(&fx.ctx, &[]).map_err(fail)?;
                if alone != SatResult::Unknown && expected != SatResult::Unknown {
                    prop_assert_eq!(alone, expected);
                }
            }
            SatResult::Unknown => {}
        }
        Ok(())
    })
}

/// Popping a scope retracts what was asserted in it.
pub(super) fn pop_retracts<B: Backend + Default>(
    first: &FormulaR,
    second: &FormulaR,
) -> Result<(), TestCaseError> {
    crate::syntax::testing::with_fixture(|fx| {
        let a = fx.formula(first);
        let a = fx.close(a);
        let b = fx.formula(second);
        let b = fx.close(b);
        let mut s = solver::<B>()?;
        s.add(&fx.ctx, &[a]).map_err(fail)?;
        let before = s.check(&fx.ctx, &[]).map_err(fail)?;
        s.push().map_err(fail)?;
        s.add(&fx.ctx, &[b]).map_err(fail)?;
        let inside = s.check(&fx.ctx, &[]).map_err(fail)?;
        s.pop(1).map_err(fail)?;
        let after = s.check(&fx.ctx, &[]).map_err(fail)?;
        if before != SatResult::Unknown && after != SatResult::Unknown {
            prop_assert_eq!(before, after);
        }
        if before == SatResult::Unsat {
            prop_assert_ne!(inside, SatResult::Sat);
        }
        Ok(())
    })
}

/// `prenex` preserves meaning over the integers and reals, not just over
/// the reference evaluator's finite domains.
pub(super) fn prenex_is_equivalent<B: Backend + Default>(
    phi: &FormulaR,
) -> Result<(), TestCaseError> {
    crate::syntax::testing::with_fixture(|fx| {
        let open = fx.formula(phi);
        let closed = fx.close(open);
        let converted =
            prenex(&mut fx.ctx, closed).map_err(|e| TestCaseError::fail(e.to_string()))?;
        let mut s = solver::<B>()?;
        let same = equiv(&mut s, &mut fx.ctx, closed, converted).map_err(fail)?;
        prop_assert_ne!(same, Validity::Invalid);
        Ok(())
    })
}

/// `miniscope` preserves meaning, with quantifiers over their full domains.
pub(super) fn miniscope_is_equivalent<B: Backend + Default>(
    phi: &FormulaR,
) -> Result<(), TestCaseError> {
    crate::syntax::testing::with_fixture(|fx| {
        let open = fx.formula(phi);
        let closed = fx.close(open);
        let converted = miniscope(&mut fx.ctx, closed);
        let mut s = solver::<B>()?;
        let same = equiv(&mut s, &mut fx.ctx, closed, converted).map_err(fail)?;
        prop_assert_ne!(same, Validity::Invalid);
        Ok(())
    })
}

/// Does `premise` entail that `a` and `b` are equivalent? Not `Invalid`.
fn equivalent_given<'id, B: Backend + Default>(
    fx: &mut Fixture<'id>,
    premise: Formula<'id>,
    a: Formula<'id>,
    b: Formula<'id>,
) -> Result<(), TestCaseError> {
    let same = fx.ctx.mk_iff(a, b);
    let mut s = solver::<B>()?;
    let valid = entails(&mut s, &mut fx.ctx, premise, same).map_err(fail)?;
    prop_assert_ne!(
        valid,
        Validity::Invalid,
        "{} and {} differ under {}",
        fx.ctx.display(a),
        fx.ctx.display(b),
        fx.ctx.display(premise)
    );
    Ok(())
}

/// DDA simplification of `phi` with `context` asserted gives a formula
/// over the same symbols, equivalent to `phi` wherever `context` holds, and
/// leaves the solver's assertions as they were.
pub(super) fn dda_is_equivalent<B: Backend + Default>(
    context: &FormulaR,
    phi: &FormulaR,
) -> Result<(), TestCaseError> {
    crate::syntax::testing::with_fixture(|fx| {
        let context = fx.formula(context);
        let context = fx.close(context);
        let phi = fx.formula(phi);
        let phi = fx.close(phi);
        let mut s = solver_with_timeout::<B>(LEAF_TIMEOUT)?;
        s.add(&fx.ctx, &[context]).map_err(fail)?;
        let simple = simplify_dda(&mut fx.ctx, &mut s, phi).map_err(fail)?;
        prop_assert!(fx.ctx.symbols(simple).is_subset(&fx.ctx.symbols(phi)));
        equivalent_given::<B>(fx, context, phi, simple)?;
        // The assertions are just `context` again: `phi` and its negation
        // are not ruled out unless `context` rules them out.
        let alone = solver::<B>()?
            .check(&fx.ctx, &[context, phi])
            .map_err(fail)?;
        let after = s.check(&fx.ctx, &[phi]).map_err(fail)?;
        if alone != SatResult::Unknown && after != SatResult::Unknown {
            prop_assert_eq!(alone, after);
        }
        Ok(())
    })
}

/// The core `simplify_conjunction` picks from `literals` is a subset that,
/// with `context`, implies all of them; and the solver's assertions are as
/// they were.
pub(super) fn conjunction_core_implies<B: Backend + Default>(
    context: &FormulaR,
    literals: &[FormulaR],
) -> Result<(), TestCaseError> {
    crate::syntax::testing::with_fixture(|fx| {
        let context = fx.formula(context);
        let context = fx.close(context);
        let cube: Vec<Formula<'_>> = literals
            .iter()
            .map(|l| {
                let l = fx.formula(l);
                fx.close(l)
            })
            .collect();
        let mut s = solver::<B>()?;
        s.add(&fx.ctx, &[context]).map_err(fail)?;
        let core = simplify_conjunction(&mut fx.ctx, &mut s, &cube).map_err(fail)?;
        prop_assert!(core.iter().all(|c| cube.contains(c)));
        // The assertions are just `context` again.
        let mut with_context = cube.clone();
        with_context.push(context);
        let alone = solver::<B>()?.check(&fx.ctx, &with_context).map_err(fail)?;
        let after = s.check(&fx.ctx, &cube).map_err(fail)?;
        if alone != SatResult::Unknown && after != SatResult::Unknown {
            prop_assert_eq!(alone, after);
        }
        let core = fx.ctx.mk_and(&core);
        let all = fx.ctx.mk_and(&cube);
        let premise = fx.ctx.mk_and(&[context, core]);
        let mut checker = solver::<B>()?;
        let valid = entails(&mut checker, &mut fx.ctx, premise, all).map_err(fail)?;
        prop_assert_ne!(valid, Validity::Invalid);
        Ok(())
    })
}

/// Division by zero is a function of the dividend, which models report.
pub(super) fn division_by_zero<B: Backend + Default>() -> Result<(), TestCaseError> {
    crate::syntax::testing::with_fixture(|fx| {
        let [r0, r1] = fx.reals[..] else {
            return Err(TestCaseError::fail("two real symbols"));
        };
        let (x, y) = (fx.arith_const(r0), fx.arith_const(r1));
        let ctx = &mut fx.ctx;
        let zero = ctx.mk_zero();
        let five = ctx.mk_int(5);
        let six = ctx.mk_int(6);
        let x0 = ctx.mk_div(x, zero);
        let y0 = ctx.mk_div(y, zero);
        let x0_is_5 = ctx.mk_eq(x0, five);
        let y0_is_6 = ctx.mk_eq(y0, six);
        let same = ctx.mk_eq(x, y);
        let mut s = solver::<B>()?;
        // `x / 0 = 5` is satisfiable, and the model says what `x / 0` is.
        s.add(&fx.ctx, &[x0_is_5]).map_err(fail)?;
        prop_assert_eq!(s.check(&fx.ctx, &[]).map_err(fail)?, SatResult::Sat);
        let interp = model_of(&mut s, fx)?;
        prop_assert!(satisfies(fx, &interp, &[x0_is_5])?);
        // But it is a function: equal dividends have equal quotients.
        s.add(&fx.ctx, &[y0_is_6, same]).map_err(fail)?;
        prop_assert_eq!(s.check(&fx.ctx, &[]).map_err(fail)?, SatResult::Unsat);
        Ok(())
    })
}

fn app<'id>(
    ctx: &mut crate::syntax::Context<'id>,
    sym: crate::syntax::Symbol<'id>,
    args: &[Expr<'id>],
) -> Result<Expr<'id>, TestCaseError> {
    ctx.mk_app(sym, args)
        .map_err(|e| TestCaseError::fail(format!("{e:?}")))
}

/// Function symbols are uninterpreted, and models give them bodies.
pub(super) fn functions<B: Backend + Default>() -> Result<(), TestCaseError> {
    crate::syntax::testing::with_fixture(|fx| {
        let ctx = &mut fx.ctx;
        let f = ctx.mk_symbol("f", Typ::Fun(vec![TypFo::Int, TypFo::Real], TypFo::Int));
        let p = ctx.mk_symbol("p", Typ::Fun(vec![TypFo::Int], TypFo::Bool));
        let k = ctx.mk_symbol("k", Typ::Int);
        let k_expr = ctx
            .mk_const(k)
            .map_err(|e| TestCaseError::fail(format!("{e:?}")))?;
        let one = ctx.mk_int(1);
        let half = ctx.mk_real(QQ::of_frac(1, 2).unwrap_or_else(QQ::one));
        let f1 = crate::syntax::testing::arith(app(ctx, f, &[one.into(), half.into()])?);
        let fk = crate::syntax::testing::arith(app(ctx, f, &[k_expr, half.into()])?);
        let pk = as_formula(app(ctx, p, &[k_expr])?);
        let p1 = as_formula(app(ctx, p, &[one.into()])?);
        let two = ctx.mk_int(2);
        let three = ctx.mk_int(3);
        let f1_is_2 = ctx.mk_eq(f1, two);
        let fk_is_3 = ctx.mk_eq(fk, three);
        let not_p1 = ctx.mk_not(p1);
        let mut s = solver::<B>()?;
        s.add(&fx.ctx, &[f1_is_2, fk_is_3, pk, not_p1])
            .map_err(fail)?;
        prop_assert_eq!(s.check(&fx.ctx, &[]).map_err(fail)?, SatResult::Sat);
        let interp = model_of(&mut s, fx)?;
        prop_assert!(satisfies(fx, &interp, &[f1_is_2, fk_is_3, pk, not_p1])?);
        prop_assert!(matches!(interp.get(f), Some(Value::Fun(_))));
        // `k` differs from 1, since `f` is a function.
        prop_assert_ne!(interp.get(k), Some(&Value::Real(QQ::one())));
        // Models are complete: a symbol the solver never saw has its
        // type's default.
        prop_assert!(interp.is_complete());
        let unseen = fx.ctx.mk_symbol("unseen", Typ::Real);
        prop_assert_eq!(
            interp.constant(&fx.ctx, unseen),
            Some(crate::interpretation::Scalar::Real(QQ::zero()))
        );
        Ok(())
    })
}

/// Quantifiers range over all integers or reals.
pub(super) fn quantifiers<B: Backend + Default>() -> Result<(), TestCaseError> {
    crate::syntax::testing::with_fixture(|fx| {
        let ctx = &mut fx.ctx;
        let two = ctx.mk_int(2);
        let one = ctx.mk_int(1);
        let mut halves = Vec::new();
        for typ in [TypFo::Int, TypFo::Real] {
            let x = crate::syntax::testing::arith(ctx.mk_var(0, typ));
            let twice = ctx.mk_mul(&[two, x]);
            let is_one = ctx.mk_eq(twice, one);
            let q = ctx
                .mk_exists("x", typ, is_one)
                .map_err(|e| TestCaseError::fail(format!("{e:?}")))?;
            halves.push(q);
        }
        let mut s = solver::<B>()?;
        // No integer is a half; some real is.
        let [int_half, real_half] = halves[..] else {
            return Err(TestCaseError::fail("two formulas"));
        };
        prop_assert_eq!(
            s.check(&fx.ctx, &[int_half]).map_err(fail)?,
            SatResult::Unsat
        );
        prop_assert_eq!(
            s.check(&fx.ctx, &[real_half]).map_err(fail)?,
            SatResult::Sat
        );
        Ok(())
    })
}

/// Misuse is reported, not ignored.
pub(super) fn misuse_is_reported<B: Backend + Default>() -> Result<(), TestCaseError> {
    crate::syntax::testing::with_fixture(|fx| {
        let mut s = solver::<B>()?;
        let open = as_formula(fx.ctx.mk_var(0, TypFo::Bool));
        prop_assert_eq!(s.add(&fx.ctx, &[open]), Err(Error::NotClosed));
        prop_assert_eq!(s.check(&fx.ctx, &[open]), Err(Error::NotClosed));
        prop_assert_eq!(
            s.pop(1),
            Err(Error::Pop {
                requested: 1,
                depth: 0
            })
        );
        prop_assert_eq!(s.model(&mut fx.ctx), Err(Error::NoModel));
        prop_assert_eq!(s.unsat_core(), Err(Error::NoCore));
        let t = fx.ctx.mk_true();
        prop_assert_eq!(s.check(&fx.ctx, &[t]).map_err(fail)?, SatResult::Sat);
        // A change discards the model.
        s.push().map_err(fail)?;
        prop_assert_eq!(s.model(&mut fx.ctx), Err(Error::NoModel));
        Ok(())
    })
}

/// Instantiate the properties for a backend.
macro_rules! backend_tests {
    ($name:ident, $backend:ty) => {
        mod $name {
            use proptest::prelude::*;

            use crate::syntax::testing::{lira_formula, model, qf_formula};

            type B = $backend;

            proptest! {
                #![proptest_config(ProptestConfig::with_cases(64))]

                #[test]
                fn models_satisfy(phi in lira_formula(false), m in model()) {
                    super::models_satisfy::<B>(&phi, &m)?;
                }

                #[test]
                fn pinned_formulas_agree(phi in qf_formula(), m in model()) {
                    super::pinned_formulas_agree::<B>(&phi, &m)?;
                }

                #[test]
                fn assumptions_and_cores(
                    a in lira_formula(false),
                    bs in proptest::collection::vec(lira_formula(false), 0..4),
                ) {
                    super::assumptions_and_cores::<B>(&a, &bs)?;
                }

                #[test]
                fn pop_retracts(a in lira_formula(false), b in lira_formula(false)) {
                    super::pop_retracts::<B>(&a, &b)?;
                }

                #[test]
                fn prenex_is_equivalent(phi in lira_formula(true)) {
                    super::prenex_is_equivalent::<B>(&phi)?;
                }

                #[test]
                fn miniscope_is_equivalent(phi in lira_formula(true)) {
                    super::miniscope_is_equivalent::<B>(&phi)?;
                }

                #[test]
                fn dda_is_equivalent(context in lira_formula(false), phi in lira_formula(false)) {
                    super::dda_is_equivalent::<B>(&context, &phi)?;
                }

                #[test]
                fn conjunction_core_implies(
                    context in lira_formula(false),
                    literals in proptest::collection::vec(lira_formula(false), 0..5),
                ) {
                    super::conjunction_core_implies::<B>(&context, &literals)?;
                }
            }

            #[test]
            fn division_by_zero() -> Result<(), TestCaseError> {
                super::division_by_zero::<B>()
            }

            #[test]
            fn functions() -> Result<(), TestCaseError> {
                super::functions::<B>()
            }

            #[test]
            fn quantifiers() -> Result<(), TestCaseError> {
                super::quantifiers::<B>()
            }

            #[test]
            fn misuse_is_reported() -> Result<(), TestCaseError> {
                super::misuse_is_reported::<B>()
            }
        }
    };
}

#[cfg(feature = "z3")]
backend_tests!(z3, crate::smt::z3::Z3);

#[cfg(feature = "cvc5")]
backend_tests!(cvc5, crate::smt::cvc5::Cvc5);

/// Z3 and cvc5 never contradict each other.
#[cfg(all(feature = "z3", feature = "cvc5"))]
mod agreement {
    use proptest::prelude::*;

    use super::{fail, solver};
    use crate::smt::{cvc5::Cvc5, z3::Z3, SatResult, Solver};
    use crate::syntax::testing::{lira_formula, with_fixture};

    proptest! {
        #![proptest_config(ProptestConfig::with_cases(64))]

        #[test]
        fn backends_agree(phi in lira_formula(true)) {
            with_fixture(|fx| {
                let open = fx.formula(&phi);
                let closed = fx.close(open);
                let mut z3 = solver::<Z3>()?;
                let mut cvc5 = solver::<Cvc5>()?;
                let a = z3.check(&fx.ctx, &[closed]).map_err(fail)?;
                let b = cvc5.check(&fx.ctx, &[closed]).map_err(fail)?;
                let contradict = matches!(
                    (a, b),
                    (SatResult::Sat, SatResult::Unsat) | (SatResult::Unsat, SatResult::Sat)
                );
                prop_assert!(!contradict, "z3 says {:?}, cvc5 says {:?}", a, b);
                Ok(())
            })?;
        }
    }
}
