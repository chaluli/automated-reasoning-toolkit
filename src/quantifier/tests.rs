//! Properties of virtual substitution, model-based projection and
//! quantifier elimination.
//!
//! Virtual substitution is specified by what a virtual term means: in a
//! model, `t + eps` stands for any value strictly between `t` and the next
//! bound above it, and minus infinity for any value below every bound, where
//! the bounds are the values at which an atom of the formula changes truth.

#![expect(clippy::panic, reason = "test-only code; failures should be loud")]

use proptest::prelude::*;

use super::{
    mbp_virtual_term, select_real_term, virtual_substitution, ProjectionError, VirtualTerm,
};
use crate::linalg::affine::{dim_of_sym, evaluate_linterm, linterm_of};
use crate::linalg::QQVector;
use crate::num::testing::frac;
use crate::num::QQ;
use crate::syntax::testing::{
    as_formula, linear_atom, linear_formula, linear_term, mixed_atom, model, with_fixture, Fixture,
    Model,
};
use crate::syntax::{Atom, Expr, Formula, FormulaView, Symbol, Typ};

/// The bounds `-s/a` that the atoms `a*x + s op 0` of `phi` (with `a`
/// nonzero) put on `x`.
fn bounds<'id>(fx: &Fixture<'id>, x: Symbol<'id>, phi: Formula<'id>) -> Vec<QQVector> {
    let mut found = Vec::new();
    crate::syntax::traverse::visit(&fx.ctx, phi.id, |id| {
        let Expr::Formula(f) = fx.ctx.id_to_expr_pub(id) else {
            return;
        };
        let FormulaView::Atom(Atom::Arith(_, s, t)) = fx.ctx.view_formula(f) else {
            return;
        };
        let (Ok(s), Ok(t)) = (linterm_of(&fx.ctx, s), linterm_of(&fx.ctx, t)) else {
            panic!("generated atoms are linear");
        };
        let (a, rest) = (s - t).pivot(dim_of_sym(x));
        if !a.is_zero() {
            found.push(rest.scalar_mul(&-a.inverse()));
        }
    });
    found
}

/// The real constant the tests eliminate.
fn eliminated<'id>(fx: &Fixture<'id>) -> Symbol<'id> {
    match fx.reals.first() {
        Some(x) => *x,
        None => panic!("the fixture has a real constant"),
    }
}

/// The value of `v` in `m`.
fn value<'id>(fx: &Fixture<'id>, m: &Model<'id>, v: &QQVector) -> QQ {
    let lookup = |s: Symbol<'id>| {
        m.consts
            .iter()
            .find_map(|(t, q)| (*t == s).then(|| q.clone()))
            .unwrap_or_else(|| panic!("no value for {s:?}"))
    };
    evaluate_linterm(&fx.ctx, lookup, v).unwrap_or_else(|| panic!("not a symbol vector"))
}

fn fail(e: impl std::fmt::Display) -> TestCaseError {
    TestCaseError::fail(e.to_string())
}

proptest! {
    /// Substituting a virtual term gives the formula's value at any point
    /// the virtual term stands for.
    #[test]
    fn substitution_is_evaluation_at_the_point(
        phi in linear_formula(false),
        t in linear_term(false),
        kind in 0..3_u8,
        m in model(),
    ) {
        with_fixture(|fx| {
            let x = eliminated(fx);
            let phi = fx.formula(&phi);
            let t = fx.term(&t);
            let (_, t) = linterm_of(&fx.ctx, t).map_err(fail)?.pivot(dim_of_sym(x));
            let m = fx.model(&m);
            let t_val = value(fx, &m, &t);
            let bounds: Vec<QQ> = bounds(fx, x, phi).iter().map(|b| value(fx, &m, b)).collect();
            let (vt, point) = match kind {
                0 => (VirtualTerm::Term(t), t_val),
                1 => {
                    let next = bounds.iter().filter(|b| **b > t_val).min();
                    let point = match next {
                        Some(b) => (t_val + b.clone()) * frac(1, 2),
                        None => t_val + QQ::one(),
                    };
                    (VirtualTerm::PlusEpsilon(t), point)
                }
                _ => {
                    let lowest = bounds.iter().min().cloned().unwrap_or_else(QQ::zero);
                    (VirtualTerm::MinusInfinity, lowest - QQ::one())
                }
            };
            let psi = virtual_substitution(&mut fx.ctx, x, &vt, phi).map_err(fail)?;
            prop_assert!(!fx.ctx.symbols(psi).contains(&x));
            let mut at = m.clone();
            at.set_const(x, point);
            prop_assert_eq!(fx.holds(&at, psi), fx.holds(&at, phi));
            Ok(())
        })?;
    }

    /// The virtual term selected from an implicant of a formula that holds in
    /// a model is
    /// minus infinity or built from a bound in the formula (so there are
    /// finitely many), and substituting it keeps the formula, and the
    /// implicant, true in the model.
    #[test]
    fn projection_holds_in_the_model(
        phi in linear_formula(false),
        m in model(),
        snap in any::<Option<prop::sample::Index>>(),
    ) {
        with_fixture(|fx| {
            let x = eliminated(fx);
            let phi = fx.formula(&phi);
            let m = snap_to_bound(fx, x, phi, fx.model(&m), snap);
            // Whichever of `phi` and its negation holds.
            let phi = if fx.holds(&m, phi) { phi } else { fx.ctx.mk_not(phi) };
            let (interp, vars) = fx.interpretation(&m);
            let Some(literals) = interp.select_implicant(&mut fx.ctx, &vars, phi).map_err(fail)? else {
                return Err(TestCaseError::fail("no implicant of a true formula"));
            };
            let vt = mbp_virtual_term(&fx.ctx, &interp, x, &literals).map_err(fail)?;
            if let VirtualTerm::Term(b) | VirtualTerm::PlusEpsilon(b) = &vt {
                prop_assert!(bounds(fx, x, phi).contains(b), "{vt:?} is not from a bound");
            }
            let psi = virtual_substitution(&mut fx.ctx, x, &vt, phi).map_err(fail)?;
            prop_assert!(fx.holds(&m, psi));
            let cube = fx.ctx.mk_and(&literals);
            let projected = virtual_substitution(&mut fx.ctx, x, &vt, cube).map_err(fail)?;
            prop_assert!(fx.holds(&m, projected));
            Ok(())
        })?;
    }

    /// The same for any literals (atoms or their negations) true in the
    /// model, not only those `select_implicant` gives.
    #[test]
    fn projection_of_literals_holds_in_the_model(
        atoms in prop::collection::vec(linear_atom(false), 1..6),
        m in model(),
        snap in any::<Option<prop::sample::Index>>(),
    ) {
        with_fixture(|fx| {
            let x = eliminated(fx);
            let atoms: Vec<Formula<'_>> = atoms.iter().map(|a| fx.formula(a)).collect();
            let all = fx.ctx.mk_and(&atoms);
            let m = snap_to_bound(fx, x, all, fx.model(&m), snap);
            let literals: Vec<Formula<'_>> = atoms
                .iter()
                .map(|&a| if fx.holds(&m, a) { a } else { fx.ctx.mk_not(a) })
                .collect();
            let (interp, _) = fx.interpretation(&m);
            let vt = mbp_virtual_term(&fx.ctx, &interp, x, &literals).map_err(fail)?;
            if let VirtualTerm::Term(b) | VirtualTerm::PlusEpsilon(b) = &vt {
                prop_assert!(bounds(fx, x, all).contains(b), "{vt:?} is not from a bound");
            }
            let cube = fx.ctx.mk_and(&literals);
            let projected = virtual_substitution(&mut fx.ctx, x, &vt, cube).map_err(fail)?;
            prop_assert!(fx.holds(&m, projected));
            Ok(())
        })?;
    }
}

proptest! {
    /// A real term selected from literals true in a model keeps them true
    /// there when it replaces `x`, does not mention `x`, and is built from
    /// the literals' bounds on `x` (so there are finitely many).
    #[test]
    fn selected_real_term_holds_in_the_model(
        atoms in prop::collection::vec(linear_atom(false), 1..6),
        m in model(),
        snap in any::<Option<prop::sample::Index>>(),
    ) {
        with_fixture(|fx| {
            let x = eliminated(fx);
            let atoms: Vec<Formula<'_>> = atoms.iter().map(|a| fx.formula(a)).collect();
            let all = fx.ctx.mk_and(&atoms);
            let m = snap_to_bound(fx, x, all, fx.model(&m), snap);
            let literals: Vec<Formula<'_>> = atoms
                .iter()
                .map(|&a| if fx.holds(&m, a) { a } else { fx.ctx.mk_not(a) })
                .collect();
            let (interp, _) = fx.interpretation(&m);
            let t = select_real_term(&mut fx.ctx, &interp, x, &literals).map_err(fail)?;
            prop_assert!(t.coeff(dim_of_sym(x)).is_zero(), "{t:?} mentions x");
            // The candidates: bounds, midpoints of two, a bound plus or
            // minus one, and zero.
            let bounds = bounds(fx, x, all);
            let one = QQVector::of_term(crate::linalg::affine::CONST_DIM, QQ::one());
            let half = QQ::of_i64(2).inverse();
            let from_bounds = t.is_zero()
                || bounds.iter().any(|b| {
                    *b == t
                        || b.clone() + one.clone() == t
                        || b.clone() - one.clone() == t
                        || bounds.iter().any(|c| (b.clone() + c.clone()).scalar_mul(&half) == t)
                });
            prop_assert!(from_bounds, "{t:?} is not built from a bound");
            let term = crate::linalg::affine::of_linterm(&mut fx.ctx, &t)
                .unwrap_or_else(|| panic!("a term of symbols"));
            let map = crate::syntax::SymbolMap::from([(x, Expr::ArithTerm(term))]);
            let cube = fx.ctx.mk_and(&literals);
            let substituted = crate::syntax::substitute_map(&mut fx.ctx, &map, cube.into()).map_err(fail)?;
            prop_assert!(fx.holds(&m, as_formula(substituted)));
            Ok(())
        })?;
    }
}

proptest! {
    /// The same for literals that mix integers and reals, with `x` under
    /// `floor`: the selected term keeps them true and does not mention `x`
    /// (in its floor atoms neither).
    #[test]
    fn selected_real_term_holds_for_mixed_literals(
        atoms in prop::collection::vec(mixed_atom(false), 1..6),
        m in model(),
    ) {
        with_fixture(|fx| {
            let x = eliminated(fx);
            let atoms: Vec<Formula<'_>> = atoms.iter().map(|a| fx.formula(a)).collect();
            let m = fx.model(&m);
            let literals: Vec<Formula<'_>> = atoms
                .iter()
                .map(|&a| if fx.holds(&m, a) { a } else { fx.ctx.mk_not(a) })
                .collect();
            let (interp, _) = fx.interpretation(&m);
            let t = select_real_term(&mut fx.ctx, &interp, x, &literals).map_err(fail)?;
            let term = crate::linalg::affine::of_linterm(&mut fx.ctx, &t)
                .unwrap_or_else(|| panic!("a term of symbols and floor atoms"));
            prop_assert!(!fx.ctx.symbols(term).contains(&x), "{} mentions x", fx.ctx.display(term));
            let map = crate::syntax::SymbolMap::from([(x, Expr::ArithTerm(term))]);
            let cube = fx.ctx.mk_and(&literals);
            let substituted = crate::syntax::substitute_map(&mut fx.ctx, &map, cube.into()).map_err(fail)?;
            prop_assert!(fx.holds(&m, as_formula(substituted)), "{}", fx.ctx.display(term));
            Ok(())
        })?;
    }
}

/// `m`, with `x` moved onto the value of one of the bounds `phi` puts on
/// it if `snap` says so: a random model rarely hits a bound exactly.
fn snap_to_bound<'id>(
    fx: &Fixture<'id>,
    x: Symbol<'id>,
    phi: Formula<'id>,
    mut m: Model<'id>,
    snap: Option<prop::sample::Index>,
) -> Model<'id> {
    let bounds = bounds(fx, x, phi);
    if let (Some(i), false) = (snap, bounds.is_empty()) {
        let v = value(fx, &m, i.get(&bounds));
        m.set_const(x, v);
    }
    m
}

#[test]
fn misuse_is_reported() -> Result<(), TestCaseError> {
    with_fixture(|fx| {
        let (&[x, y, ..], &[i, ..]) = (fx.reals.as_slice(), fx.ints.as_slice()) else {
            panic!("the fixture has two reals and an integer");
        };
        let (tx, ty) = (fx.arith_const(x), fx.arith_const(y));
        let one = fx.ctx.mk_one();
        let xy = fx.ctx.mk_mul(&[tx, ty]);
        let nonlinear = fx.ctx.mk_leq(xy, one);
        let linear = fx.ctx.mk_leq(tx, one);
        let vt = VirtualTerm::MinusInfinity;

        let r = virtual_substitution(&mut fx.ctx, i, &vt, linear);
        prop_assert!(matches!(r, Err(ProjectionError::NotReal { .. })), "{r:?}");
        let r = virtual_substitution(&mut fx.ctx, x, &vt, nonlinear);
        prop_assert!(matches!(r, Err(ProjectionError::Nonlinear { .. })), "{r:?}");
        let circular = VirtualTerm::Term(QQVector::of_term(dim_of_sym(x), QQ::one()));
        let r = virtual_substitution(&mut fx.ctx, x, &circular, linear);
        prop_assert!(matches!(r, Err(ProjectionError::Circular { .. })), "{r:?}");
        // A coordinate that is no symbol or term of the context.
        let nowhere = crate::linalg::Dim(i64::MAX);
        let stray = VirtualTerm::PlusEpsilon(QQVector::of_term(nowhere, QQ::one()));
        let r = virtual_substitution(&mut fx.ctx, x, &stray, linear);
        prop_assert!(
            matches!(r, Err(ProjectionError::Coordinate { .. })),
            "{r:?}"
        );
        // `x` as an argument of an uninterpreted function.
        let f = fx.ctx.mk_symbol(
            "f",
            Typ::Fun(vec![crate::syntax::TypFo::Real], crate::syntax::TypFo::Bool),
        );
        let fx_app = fx.ctx.mk_app(f, &[tx.into()]).map_err(fail)?;
        let r = virtual_substitution(&mut fx.ctx, x, &vt, as_formula(fx_app));
        prop_assert!(matches!(r, Err(ProjectionError::Nonlinear { .. })), "{r:?}");

        // A literal that is false in the model, and a model without `x`.
        let two = fx.ctx.mk_int(2);
        let false_here = fx.ctx.mk_leq(two, tx);
        let mut interp = crate::interpretation::Interpretation::new();
        let r = mbp_virtual_term(&fx.ctx, &interp, x, &[false_here]);
        prop_assert!(matches!(r, Err(ProjectionError::Unbound { .. })), "{r:?}");
        interp
            .insert(&fx.ctx, x, crate::interpretation::Value::Real(QQ::zero()))
            .map_err(fail)?;
        let r = mbp_virtual_term(&fx.ctx, &interp, x, &[false_here]);
        prop_assert_eq!(r, Err(ProjectionError::Unsatisfied));
        Ok(())
    })
}

/// Integer projection, specified the same way: substituting an integer
/// virtual term is evaluation at its value, and the term selected from true
/// literals keeps them true.
mod integer {
    use proptest::prelude::*;

    use super::fail;
    use crate::linalg::affine::{dim_of_sym, CONST_DIM};
    use crate::linalg::QQVector;
    use crate::num::{QQ, ZZ};
    use crate::quantifier::{
        int_substitution, mbp_int_term, IntVirtualTerm, ProjectionError, Round,
    };
    use crate::syntax::testing::{
        mixed_atom, mixed_formula, presburger_atom, presburger_formula, with_fixture, Fixture,
        FormulaR, Model,
    };
    use crate::syntax::{Formula, Symbol};

    /// Integer formulas, or formulas that mix integers and reals.
    fn int_or_mixed() -> impl Strategy<Value = FormulaR> {
        prop_oneof![presburger_formula(false), mixed_formula(false)]
    }

    /// The integer constant the tests eliminate, and the other one.
    fn eliminated<'id>(fx: &Fixture<'id>) -> (Symbol<'id>, Symbol<'id>) {
        match fx.ints.as_slice() {
            &[x, y, ..] => (x, y),
            _ => panic!("the fixture has two integer constants"),
        }
    }

    /// Check that projecting `x` from `literals`, which hold in `m`, keeps
    /// them true there.
    fn projects<'id>(
        fx: &mut Fixture<'id>,
        m: &Model<'id>,
        x: Symbol<'id>,
        literals: &[Formula<'id>],
    ) -> Result<IntVirtualTerm, TestCaseError> {
        let (interp, _) = fx.interpretation(m);
        let vt = mbp_int_term(&mut fx.ctx, &interp, x, literals).map_err(fail)?;
        prop_assert!(vt.term().coeff(dim_of_sym(x)).is_zero());
        let cube = fx.ctx.mk_and(literals);
        let projected = int_substitution(&mut fx.ctx, x, &vt, cube).map_err(fail)?;
        prop_assert!(fx.holds(m, projected), "{vt:?}");
        Ok(vt)
    }

    proptest! {
        /// `phi[x := vt]` holds in a model exactly when `phi` holds there with
        /// `x` set to the value of `vt`.
        #[test]
        fn substitution_is_evaluation_at_the_point(
            phi in int_or_mixed(),
            coeffs in (-3_i64..=3, -3_i64..=3, -3_i64..=3),
            divisor in 1_i64..=4,
            ceiling in any::<bool>(),
            offset in -3_i64..=3,
            m in crate::syntax::testing::model(),
        ) {
            with_fixture(|fx| {
                let (x, y) = eliminated(fx);
                let Some(&r) = fx.reals.first() else {
                    panic!("the fixture has a real constant");
                };
                let phi = fx.formula(&phi);
                let mut term = QQVector::of_term(dim_of_sym(y), QQ::of_i64(coeffs.0));
                term.add_term(dim_of_sym(r), QQ::of_i64(coeffs.1));
                term.add_term(CONST_DIM, QQ::of_i64(coeffs.2));
                let term = term.scalar_mul(&QQ::of_i64(divisor).inverse());
                let round = if ceiling { Round::Ceiling } else { Round::Floor };
                let vt = IntVirtualTerm::new(term, round, ZZ::of_i64(offset));
                let m = fx.model(&m);
                let (interp, _) = fx.interpretation(&m);
                let point = vt.value(&fx.ctx, &interp).map_err(fail)?;
                let psi = int_substitution(&mut fx.ctx, x, &vt, phi).map_err(fail)?;
                prop_assert!(!fx.ctx.symbols(psi).contains(&x));
                let mut at = m.clone();
                at.set_const(x, QQ::of_zz(&point));
                prop_assert_eq!(fx.holds(&m, psi), fx.holds(&at, phi));
                Ok(())
            })?;
        }

        /// Projecting `x` from an implicant of a formula that holds in a model
        /// keeps the formula, and the implicant, true in the model.
        #[test]
        fn projection_holds_in_the_model(
            phi in int_or_mixed(),
            m in crate::syntax::testing::model(),
        ) {
            with_fixture(|fx| {
                let (x, _) = eliminated(fx);
                let phi = fx.formula(&phi);
                let m = fx.model(&m);
                let phi = if fx.holds(&m, phi) { phi } else { fx.ctx.mk_not(phi) };
                let (interp, vars) = fx.interpretation(&m);
                let Some(literals) =
                    interp.select_implicant(&mut fx.ctx, &vars, phi).map_err(fail)?
                else {
                    return Err(TestCaseError::fail("no implicant of a true formula"));
                };
                let vt = projects(fx, &m, x, &literals)?;
                let psi = int_substitution(&mut fx.ctx, x, &vt, phi).map_err(fail)?;
                prop_assert!(fx.holds(&m, psi));
                Ok(())
            })?;
        }

        /// The same for any literals true in the model. The model moves `x`
        /// to each value in a window, so that `x` often sits on a bound or
        /// in a residue class the divisors care about.
        #[test]
        fn projection_of_literals_holds_in_the_model(
            atoms in prop::collection::vec(
                prop_oneof![presburger_atom(false, false), mixed_atom(false)],
                1..6,
            ),
            m in crate::syntax::testing::model(),
            shift in -6_i64..=6,
        ) {
            with_fixture(|fx| {
                let (x, _) = eliminated(fx);
                let atoms: Vec<Formula<'_>> = atoms.iter().map(|a| fx.formula(a)).collect();
                let mut m = fx.model(&m);
                m.set_const(x, QQ::of_i64(shift));
                let literals: Vec<Formula<'_>> = atoms
                    .iter()
                    .map(|&a| if fx.holds(&m, a) { a } else { fx.ctx.mk_not(a) })
                    .collect();
                projects(fx, &m, x, &literals)?;
                Ok(())
            })?;
        }
    }

    #[test]
    fn misuse_is_reported() -> Result<(), TestCaseError> {
        with_fixture(|fx| {
            let (x, y) = eliminated(fx);
            let Some(&r) = fx.reals.first() else {
                panic!("the fixture has a real constant");
            };
            let (tx, ty) = (fx.arith_const(x), fx.arith_const(y));
            let one = fx.ctx.mk_one();
            let xy = fx.ctx.mk_mul(&[tx, ty]);
            let nonlinear = fx.ctx.mk_leq(xy, one);
            let linear = fx.ctx.mk_leq(tx, one);
            let mut interp = crate::interpretation::Interpretation::new_complete();
            for (s, v) in [(x, 0), (y, 0)] {
                interp
                    .insert(
                        &fx.ctx,
                        s,
                        crate::interpretation::Value::Real(QQ::of_i64(v)),
                    )
                    .map_err(fail)?;
            }
            let vt = IntVirtualTerm::constant(ZZ::zero());

            let r1 = mbp_int_term(&mut fx.ctx, &interp, r, &[linear]);
            prop_assert!(matches!(r1, Err(ProjectionError::NotInt { .. })), "{r1:?}");
            let r2 = int_substitution(&mut fx.ctx, r, &vt, linear);
            prop_assert!(matches!(r2, Err(ProjectionError::NotInt { .. })), "{r2:?}");
            let r3 = mbp_int_term(&mut fx.ctx, &interp, x, &[nonlinear]);
            prop_assert!(
                matches!(r3, Err(ProjectionError::Nonlinear { .. })),
                "{r3:?}"
            );
            let two = fx.ctx.mk_int(2);
            let false_here = fx.ctx.mk_leq(two, tx);
            let r5 = mbp_int_term(&mut fx.ctx, &interp, x, &[false_here]);
            prop_assert_eq!(r5, Err(ProjectionError::Unsatisfied));
            let circular = IntVirtualTerm::new(
                QQVector::of_term(dim_of_sym(x), QQ::one()),
                Round::Floor,
                ZZ::zero(),
            );
            let r6 = int_substitution(&mut fx.ctx, x, &circular, linear);
            prop_assert!(
                matches!(r6, Err(ProjectionError::Circular { .. })),
                "{r6:?}"
            );
            // `x <= v0 && v0 <= 0`, with `v0` at types `Int` and `Real`.
            let v_int = crate::syntax::testing::arith(fx.ctx.mk_var(0, crate::syntax::TypFo::Int));
            let v_real =
                crate::syntax::testing::arith(fx.ctx.mk_var(0, crate::syntax::TypFo::Real));
            let zero = fx.ctx.mk_zero();
            let (a, b) = (fx.ctx.mk_leq(tx, v_int), fx.ctx.mk_leq(v_real, zero));
            let conflicting = fx.ctx.mk_and(&[a, b]);
            let r7 = int_substitution(&mut fx.ctx, x, &vt, conflicting);
            prop_assert!(
                matches!(r7, Err(ProjectionError::Substitution(_))),
                "{r7:?}"
            );
            Ok(())
        })
    }
}

#[cfg(any(feature = "z3", feature = "cvc5"))]
mod qe {
    use proptest::prelude::*;

    use super::fail;
    use crate::quantifier::{qe_mbp, QeError};
    use crate::smt::{equiv, Backend, SmtSolver, Validity};
    use crate::syntax::testing::{
        linear_formula, mixed_formula, presburger_formula, with_fixture, FormulaR,
    };
    use crate::syntax::{Expr, TypFo};

    /// Milliseconds a check may take before answering `Unknown`.
    const TIMEOUT: u32 = 2_000;

    /// `f` with every quantifier over `from` made one over `to`.
    fn retype_binders(f: FormulaR, from: TypFo, to: TypFo) -> FormulaR {
        let typ = |t| if t == from { to } else { t };
        let go = |g: FormulaR| retype_binders(g, from, to);
        let each = |fs: Vec<FormulaR>| fs.into_iter().map(go).collect();
        match f {
            FormulaR::Exists(t, g) => FormulaR::Exists(typ(t), Box::new(go(*g))),
            FormulaR::Forall(t, g) => FormulaR::Forall(typ(t), Box::new(go(*g))),
            FormulaR::Not(g) => FormulaR::Not(Box::new(go(*g))),
            FormulaR::And(gs) => FormulaR::And(each(gs)),
            FormulaR::Or(gs) => FormulaR::Or(each(gs)),
            FormulaR::Ite(c, t, e) => {
                FormulaR::Ite(Box::new(go(*c)), Box::new(go(*t)), Box::new(go(*e)))
            }
            leaf => leaf,
        }
    }

    /// `f` with its `Int` quantifiers made `Real` ones.
    fn real_binders(f: FormulaR) -> FormulaR {
        retype_binders(f, TypFo::Int, TypFo::Real)
    }

    /// `f` with its `Real` and `Bool` quantifiers made `Int` ones, so that
    /// the integer variables the atoms use are mostly bound.
    fn int_binders(f: FormulaR) -> FormulaR {
        let f = retype_binders(f, TypFo::Real, TypFo::Int);
        retype_binders(f, TypFo::Bool, TypFo::Int)
    }

    /// Presburger formulas under a prefix of one or two `Int` quantifiers,
    /// with all their quantifiers over `Int`: most use the variables they
    /// bind.
    fn int_quantified() -> impl Strategy<Value = FormulaR> {
        (
            prop::collection::vec(any::<bool>(), 1..=2),
            presburger_formula(true),
        )
            .prop_map(|(prefix, f)| {
                prefix.into_iter().fold(int_binders(f), |g, exists| {
                    if exists {
                        FormulaR::Exists(TypFo::Int, Box::new(g))
                    } else {
                        FormulaR::Forall(TypFo::Int, Box::new(g))
                    }
                })
            })
    }

    /// Formulas mixing integers and reals under a prefix of one or two
    /// quantifiers, each over `Int` or `Real`.
    fn mixed_quantified() -> impl Strategy<Value = FormulaR> {
        (
            prop::collection::vec(any::<(bool, bool)>(), 1..=2),
            mixed_formula(true),
        )
            .prop_map(|(prefix, f)| {
                prefix.into_iter().fold(f, |g, (exists, int)| {
                    let typ = if int { TypFo::Int } else { TypFo::Real };
                    if exists {
                        FormulaR::Exists(typ, Box::new(g))
                    } else {
                        FormulaR::Forall(typ, Box::new(g))
                    }
                })
            })
    }

    /// Quantifier elimination gives a quantifier-free formula over the
    /// same symbols, equivalent to the input.
    fn eliminates<B: Backend + Default>(phi: &FormulaR) -> Result<(), TestCaseError> {
        with_fixture(|fx| {
            let open = fx.formula(phi);
            let phi = fx.close(open);
            let mut s = SmtSolver::with_backend(B::default());
            s.set_timeout(Some(TIMEOUT)).map_err(fail)?;
            let psi = match qe_mbp(&mut fx.ctx, &mut s, phi) {
                Ok(psi) => psi,
                Err(QeError::Unknown(why)) => {
                    return Err(TestCaseError::reject(format!("{why:?}")))
                }
                Err(e) => return Err(fail(e)),
            };
            let mut quantified = false;
            crate::syntax::traverse::visit(&fx.ctx, psi.id, |id| {
                quantified |= fx.ctx.node(id).is_binder();
            });
            prop_assert!(!quantified, "{}", fx.ctx.display(psi));
            prop_assert!(fx.ctx.symbols(psi).is_subset(&fx.ctx.symbols(phi)));
            match equiv(&mut s, &mut fx.ctx, phi, psi).map_err(fail)? {
                Validity::Valid => Ok(()),
                Validity::Unknown => Err(TestCaseError::reject("equivalence unknown")),
                Validity::Invalid => Err(TestCaseError::fail(format!(
                    "{} is not equivalent to {}",
                    fx.ctx.display(psi),
                    fx.ctx.display(phi)
                ))),
            }
        })
    }

    macro_rules! backend_tests {
        ($name:ident, $feature:literal, $backend:ty) => {
            #[cfg(feature = $feature)]
            mod $name {
                use super::*;

                proptest! {
                    #[test]
                    fn qe_is_equivalent(phi in linear_formula(true).prop_map(real_binders)) {
                        eliminates::<$backend>(&phi)?;
                    }

                    #[test]
                    fn qe_is_equivalent_over_mixed_arithmetic(phi in mixed_quantified()) {
                        eliminates::<$backend>(&phi)?;
                    }

                    #[test]
                    fn qe_is_equivalent_over_integers(
                        phi in int_quantified(),
                    ) {
                        eliminates::<$backend>(&phi)?;
                    }
                }

                #[test]
                fn array_quantifiers_are_unsupported() -> Result<(), TestCaseError> {
                    with_fixture(|fx| {
                        let Expr::ArrTerm(a) = fx.ctx.mk_var(0, TypFo::Arr) else {
                            panic!("an array variable is an array term");
                        };
                        let zero = fx.ctx.mk_zero();
                        let a0 = fx.ctx.mk_select(a, zero).map_err(fail)?;
                        let body = fx.ctx.mk_leq(zero, a0);
                        let phi = fx.ctx.mk_exists("a", TypFo::Arr, body).map_err(fail)?;
                        let mut s = SmtSolver::with_backend(<$backend>::default());
                        let r = qe_mbp(&mut fx.ctx, &mut s, phi);
                        prop_assert!(matches!(r, Err(QeError::Unsupported(_))), "{r:?}");
                        Ok(())
                    })
                }
            }
        };
    }

    backend_tests!(z3, "z3", crate::smt::z3::Z3);
    backend_tests!(cvc5, "cvc5", crate::smt::cvc5::Cvc5);
}
