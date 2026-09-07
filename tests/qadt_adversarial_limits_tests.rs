//! Adversarial Counterexamples & Theoretical Limits Test Suite for Quantified ADTs.
//!
//! Evaluates the 6 fundamental boundaries identified in theoretical literature:
//! 1. Limit 1: Equal-length predicates between distinct universal lists (Kröning et al. word equations).
//! 2. Limit 2: Heterogeneous coupling between ADT catamorphisms and foreign theory measures (cardinality).
//! 3. Limit 3: Hidden deep recursion via uninterpreted macros or visitors (Bradley Theorem 4 escape).
//! 4. Limit 4: Cross-variable structural relations and tree-automata-level invariants (Kostyukov et al.).
//! 5. Limit 5: Non-monotone or non-surjective catamorphisms breaking politeness (Suter-Kuncak smoothness).
//! 6. Limit 6: Quantifier alternation beyond $\exists^* \forall^*$ (alternation-induced undecidability).

use automated_reasoning_toolkit::qadt::{
    validate_adt_fragment, AdtSignature, CatamorphismKind, SelectionError,
};
use automated_reasoning_toolkit::syntax::{Context, Expr, Typ, TypFo};

#[derive(Debug, PartialEq, Eq)]
enum AdversarialCtx {}

type ListFixtureBundle = (AdtSignature, automated_reasoning_toolkit::syntax::Symbol);

fn build_adversarial_list_sig(
    ctx: &mut Context<AdversarialCtx>,
) -> Result<ListFixtureBundle, Box<dyn std::error::Error>> {
    let list_sort = ctx.mk_symbol("List", Typ::Bool);
    let mut sig = AdtSignature::new(list_sort, "List");

    let elem_typ = TypFo::Int;
    let list_typ = TypFo::Adt(list_sort);

    let cons_sym = ctx.mk_symbol("cons", Typ::Fun(vec![elem_typ, list_typ], list_typ));
    let car_sym = ctx.mk_symbol("car", Typ::Fun(vec![list_typ], elem_typ));
    let cdr_sym = ctx.mk_symbol("cdr", Typ::Fun(vec![list_typ], list_typ));
    let is_cons_sym = ctx.mk_symbol("is_cons", Typ::Fun(vec![list_typ], TypFo::Bool));

    let null_sym = ctx.mk_symbol("null", Typ::Adt(list_sort));
    let is_null_sym = ctx.mk_symbol("is_null", Typ::Fun(vec![list_typ], TypFo::Bool));

    sig.add_constructor(
        cons_sym,
        "cons",
        vec![elem_typ, list_typ],
        vec![(car_sym, "car".into()), (cdr_sym, "cdr".into())],
        (is_cons_sym, "is_cons".into()),
    )?;
    sig.add_constructor(null_sym, "null", vec![], vec![], (is_null_sym, "is_null".into()))?;

    let length_sym = ctx.mk_symbol("length", Typ::Fun(vec![list_typ], TypFo::Int));
    sig.add_catamorphism(length_sym, "length", TypFo::Int)?;

    sig.validate_well_founded()?;
    Ok((sig, length_sym))
}

// ===========================================================================
// LIMIT 1: Lists with Length and Equal-Length Predicates (Word Equations)
// ===========================================================================

#[test]
fn test_limit1_equal_length_word_equation_rejected() -> Result<(), Box<dyn std::error::Error>> {
    let mut ctx = Context::<AdversarialCtx>::new();
    let (sig, length_sym) = build_adversarial_list_sig(&mut ctx)?;

    // Construct formula with two universal variables l1, l2:
    // forall l1, l2. length(l1) == length(l2)
    let l1 = ctx.mk_adt_var(0, sig.sort);
    let l2 = ctx.mk_adt_var(1, sig.sort);

    let len_l1 = match ctx.mk_app(length_sym, &[Expr::AdtTerm(l1)]) {
        Expr::ArithTerm(t) => t,
        _ => ctx.mk_zero(),
    };
    let len_l2 = match ctx.mk_app(length_sym, &[Expr::AdtTerm(l2)]) {
        Expr::ArithTerm(t) => t,
        _ => ctx.mk_zero(),
    };

    let len_eq = ctx.mk_eq(len_l1, len_l2);

    let forall_l2 = ctx.mk_forall("l2", TypFo::Adt(sig.sort), len_eq);
    let forall_l1_l2 = ctx.mk_forall("l1", TypFo::Adt(sig.sort), forall_l2);

    let result = validate_adt_fragment(&ctx, &sig, forall_l1_l2);
    match result {
        Err(SelectionError::SyntacticGuardrailViolation(msg)) => {
            assert!(
                msg.contains("relational equality between catamorphisms of distinct universal variables"),
                "expected rejection for equal-length word-equation pattern, got {msg}"
            );
        }
        other => {
            return Err(format!(
                "expected SyntacticGuardrailViolation for Limit 1, got {other:?}"
            )
            .into());
        }
    }

    Ok(())
}

// ===========================================================================
// LIMIT 2: Heterogeneous Coupling with Finite Sets and Maps (Cardinality)
// ===========================================================================

#[test]
fn test_limit2_set_cardinality_catamorphism_coupling_rejected() -> Result<(), Box<dyn std::error::Error>> {
    let mut ctx = Context::<AdversarialCtx>::new();
    let (sig, length_sym) = build_adversarial_list_sig(&mut ctx)?;

    // Construct uninterpreted foreign theory function: card(S)
    let set_sort = ctx.mk_symbol("SetInt", Typ::Bool);
    let card_sym = ctx.mk_symbol("card", Typ::Fun(vec![TypFo::Adt(set_sort)], TypFo::Int));
    let s_const = ctx.mk_adt_var(99, set_sort);
    let card_s = match ctx.mk_app(card_sym, &[Expr::AdtTerm(s_const)]) {
        Expr::ArithTerm(t) => t,
        _ => ctx.mk_zero(),
    };

    // Universal list l: forall l. length(l) == card(S)
    let l = ctx.mk_adt_var(0, sig.sort);
    let len_l = match ctx.mk_app(length_sym, &[Expr::AdtTerm(l)]) {
        Expr::ArithTerm(t) => t,
        _ => ctx.mk_zero(),
    };

    let coupled_eq = ctx.mk_eq(len_l, card_s);
    let forall_l = ctx.mk_forall("l", TypFo::Adt(sig.sort), coupled_eq);

    let result = validate_adt_fragment(&ctx, &sig, forall_l);
    match result {
        Err(SelectionError::SyntacticGuardrailViolation(msg)) => {
            assert!(
                msg.contains("relational coupling between ADT catamorphism and foreign theory measure"),
                "expected rejection for foreign theory coupling, got {msg}"
            );
        }
        other => {
            return Err(format!(
                "expected SyntacticGuardrailViolation for Limit 2, got {other:?}"
            )
            .into());
        }
    }

    Ok(())
}

// ===========================================================================
// LIMIT 3: Hidden Deep Recursion via Uninterpreted Macros / Visitors
// ===========================================================================

#[test]
fn test_limit3_uninterpreted_macro_visitor_rejected() -> Result<(), Box<dyn std::error::Error>> {
    let mut ctx = Context::<AdversarialCtx>::new();
    let (sig, _length_sym) = build_adversarial_list_sig(&mut ctx)?;

    // Uninterpreted visitor function: Visit: List -> Int
    let list_typ = TypFo::Adt(sig.sort);
    let visit_sym = ctx.mk_symbol("Visit", Typ::Fun(vec![list_typ], TypFo::Int));

    // Universal list l: forall l. Visit(l) == 0
    let l = ctx.mk_adt_var(0, sig.sort);
    let visit_app = match ctx.mk_app(visit_sym, &[Expr::AdtTerm(l)]) {
        Expr::ArithTerm(t) => t,
        _ => ctx.mk_zero(),
    };

    let zero = ctx.mk_zero();
    let visit_eq = ctx.mk_eq(visit_app, zero);
    let forall_l = ctx.mk_forall("l", TypFo::Adt(sig.sort), visit_eq);

    let result = validate_adt_fragment(&ctx, &sig, forall_l);
    match result {
        Err(SelectionError::SyntacticGuardrailViolation(msg)) => {
            assert!(
                msg.contains("universal variable nested under uninterpreted function"),
                "expected rejection for uninterpreted visitor macro, got {msg}"
            );
        }
        other => {
            return Err(format!(
                "expected SyntacticGuardrailViolation for Limit 3, got {other:?}"
            )
            .into());
        }
    }

    Ok(())
}

// ===========================================================================
// LIMIT 4: Cross-Variable Relations & Regular Invariants in CHCs
// ===========================================================================

#[test]
fn test_limit4_cross_adt_relational_predicate_rejected() -> Result<(), Box<dyn std::error::Error>> {
    let mut ctx = Context::<AdversarialCtx>::new();
    let (sig, _length_sym) = build_adversarial_list_sig(&mut ctx)?;

    // Uninterpreted binary structural relation: Rel(l1, l2)
    let list_typ = TypFo::Adt(sig.sort);
    let rel_sym = ctx.mk_symbol(
        "Rel",
        Typ::Fun(vec![list_typ, list_typ], TypFo::Bool),
    );

    // Formula: forall l1, l2. Rel(l1, l2)
    let l1 = ctx.mk_adt_var(0, sig.sort);
    let l2 = ctx.mk_adt_var(1, sig.sort);

    let rel_app = match ctx.mk_app(rel_sym, &[Expr::AdtTerm(l1), Expr::AdtTerm(l2)]) {
        Expr::Formula(f) => f,
        _ => ctx.mk_true(),
    };

    let forall_l2 = ctx.mk_forall("l2", TypFo::Adt(sig.sort), rel_app);
    let forall_l1_l2 = ctx.mk_forall("l1", TypFo::Adt(sig.sort), forall_l2);

    let result = validate_adt_fragment(&ctx, &sig, forall_l1_l2);
    match result {
        Err(SelectionError::SyntacticGuardrailViolation(msg)) => {
            assert!(
                msg.contains("universal variable nested under uninterpreted predicate"),
                "expected rejection for multi-variable relational predicate, got {msg}"
            );
        }
        other => {
            return Err(format!(
                "expected SyntacticGuardrailViolation for Limit 4, got {other:?}"
            )
            .into());
        }
    }

    Ok(())
}

// ===========================================================================
// LIMIT 5: Non-Monotone or Non-Surjective Catamorphisms (Politeness Violation)
// ===========================================================================

#[test]
fn test_limit5_non_monotone_catamorphism_rejected() -> Result<(), Box<dyn std::error::Error>> {
    let mut ctx = Context::<AdversarialCtx>::new();
    let (mut sig, _length_sym) = build_adversarial_list_sig(&mut ctx)?;

    // Register a non-monotone catamorphism (e.g. alternating sign count or parity metric)
    let list_typ = TypFo::Adt(sig.sort);
    let parity_sym = ctx.mk_symbol("parity", Typ::Fun(vec![list_typ], TypFo::Int));
    sig.add_catamorphism_with_kind(parity_sym, "parity", TypFo::Int, CatamorphismKind::NonMonotone)?;

    // Formula: forall l. parity(l) == 1
    let l = ctx.mk_adt_var(0, sig.sort);
    let parity_l = match ctx.mk_app(parity_sym, &[Expr::AdtTerm(l)]) {
        Expr::ArithTerm(t) => t,
        _ => ctx.mk_zero(),
    };

    let one = ctx.mk_int(1);
    let parity_eq = ctx.mk_eq(parity_l, one);
    let forall_l = ctx.mk_forall("l", TypFo::Adt(sig.sort), parity_eq);

    let result = validate_adt_fragment(&ctx, &sig, forall_l);
    match result {
        Err(SelectionError::SyntacticGuardrailViolation(msg)) => {
            assert!(
                msg.contains("non-monotone catamorphism"),
                "expected rejection for non-monotone catamorphism, got {msg}"
            );
        }
        other => {
            return Err(format!(
                "expected SyntacticGuardrailViolation for Limit 5, got {other:?}"
            )
            .into());
        }
    }

    Ok(())
}

// ===========================================================================
// LIMIT 6: Quantifier Alternation Beyond ∃*∀*
// ===========================================================================

#[test]
fn test_limit6_quantifier_alternation_beyond_exists_forall_rejected() -> Result<(), Box<dyn std::error::Error>> {
    let mut ctx = Context::<AdversarialCtx>::new();
    let (sig, _length_sym) = build_adversarial_list_sig(&mut ctx)?;

    // Construct formula with ∀∃ alternation:
    // forall l. exists l'. True
    let t = ctx.mk_true();
    let exists_lp = ctx.mk_exists("lp", TypFo::Adt(sig.sort), t);
    let forall_l = ctx.mk_forall("l", TypFo::Adt(sig.sort), exists_lp);

    let result = validate_adt_fragment(&ctx, &sig, forall_l);
    match result {
        Err(SelectionError::SyntacticGuardrailViolation(msg)) => {
            assert!(
                msg.contains("quantifier alternation beyond ∃*∀*"),
                "expected rejection for quantifier alternation, got {msg}"
            );
        }
        other => {
            return Err(format!(
                "expected SyntacticGuardrailViolation for Limit 6, got {other:?}"
            )
            .into());
        }
    }

    Ok(())
}
