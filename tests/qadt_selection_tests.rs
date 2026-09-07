//! Comprehensive formal verification test suite for ADT model-guided selection (`select_ADT`).
//!
//! Validates:
//! 1. Base constructor selection ($is\_null(x)$).
//! 2. Direct equality selection ($x \approx s$).
//! 3. Single-read unrolling with base capping ($car(x) = 42 \implies cons(42, null)$).
//! 4. Multi-level nested selector unrolling ($car(cdr(x)) = 2 \implies cons(1, cons(2, null))$).
//! 5. Branching data structures (Binary Tree: $node(leaf, 10, leaf)$).
//! 6. Adversarial tester clash detection (preventing ill-formed models).
//! 7. Cycle detection and occurs check (preventing infinite cyclic terms).
//! 8. Syntactic guardrail enforcement (rejecting $\forall x.\, \varphi(cons(x, \cdot))$).
//! 9. Finite image invariance across satisfying models.

use automated_reasoning_toolkit::qadt::{
    select_adt, validate_adt_fragment, AdtModel, AdtSignature, SelectionError,
};
use automated_reasoning_toolkit::syntax::{
    AdtTermView, ArithTermView, Context, Expr, Symbol, Typ, TypFo,
};

#[derive(Debug, PartialEq, Eq)]
enum TestCtx {}


type ListSignatureBundle = (AdtSignature, Symbol, Symbol, Symbol, Symbol, Symbol, Symbol);

/// Robust setup helper using Result
fn build_list_signature(
    ctx: &mut Context<TestCtx>,
) -> Result<ListSignatureBundle, Box<dyn std::error::Error>> {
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

    sig.add_constructor(
        null_sym,
        "null",
        vec![],
        vec![],
        (is_null_sym, "is_null".into()),
    )?;

    Ok((sig, cons_sym, null_sym, car_sym, cdr_sym, is_cons_sym, is_null_sym))
}

#[test]
fn test_adt_selection_base_constructor() -> Result<(), Box<dyn std::error::Error>> {
    let mut ctx = Context::<TestCtx>::new();
    let (sig, _cons_sym, null_sym, _car_sym, _cdr_sym, _is_cons, is_null) =
        build_list_signature(&mut ctx)?;

    // Target variable x (index 0) of sort List
    let x = ctx.mk_adt_var(0, sig.sort);

    // Formula: is_null(x)
    let formula = {
        let is_null_app = ctx.mk_app(is_null, &[Expr::AdtTerm(x)]);
        match is_null_app {
            Expr::Formula(f) => f,
            _ => ctx.mk_true(),
        }
    };

    // Model: M |= is_null(x)
    let mut model = AdtModel::new();
    model.set_prop(is_null, true);

    let witness = select_adt(&mut ctx, &sig, &model, 0, sig.sort, formula)?;

    // Witness must be the null base constructor
    match ctx.view_adt_term(witness) {
        AdtTermView::Const(sym) => {
            assert_eq!(sym, null_sym);
        }
        other => return Err(format!("expected null base constructor, got {other:?}").into()),
    }

    Ok(())
}

#[test]
fn test_adt_selection_direct_equality() -> Result<(), Box<dyn std::error::Error>> {
    let mut ctx = Context::<TestCtx>::new();
    let (sig, _cons_sym, null_sym, _car_sym, _cdr_sym, _is_cons, _is_null) =
        build_list_signature(&mut ctx)?;

    let _x = ctx.mk_adt_var(0, sig.sort);
    let y = ctx.mk_adt_app(null_sym, &[]);

    // Formula is true, but model assigns x = y directly
    let formula = ctx.mk_true();

    let mut model = AdtModel::new();
    model.set_var(0, Expr::AdtTerm(y));

    let witness = select_adt(&mut ctx, &sig, &model, 0, sig.sort, formula)?;
    assert_eq!(witness, y);

    Ok(())
}

#[test]
fn test_adt_selection_single_read_with_base_capping() -> Result<(), Box<dyn std::error::Error>> {
    let mut ctx = Context::<TestCtx>::new();
    let (sig, cons_sym, null_sym, car_sym, _cdr_sym, is_cons, _is_null) =
        build_list_signature(&mut ctx)?;

    let x = ctx.mk_adt_var(0, sig.sort);

    // Formula: is_cons(x) && car(x) == 42
    let is_cons_f = match ctx.mk_app(is_cons, &[Expr::AdtTerm(x)]) {
        Expr::Formula(f) => f,
        _ => ctx.mk_true(),
    };
    let car_x = match ctx.mk_app(car_sym, &[Expr::AdtTerm(x)]) {
        Expr::ArithTerm(t) => t,
        _ => ctx.mk_zero(),
    };
    let c42 = ctx.mk_int(42);
    let car_eq = ctx.mk_eq(car_x, c42);
    let formula = ctx.mk_and(&[is_cons_f, car_eq]);

    // Model: M |= is_cons(x), M(car(x)) = 42
    let mut model = AdtModel::new();
    model.set_prop(is_cons, true);
    model.set_term(Expr::ArithTerm(car_x), Expr::ArithTerm(c42));

    let witness = select_adt(&mut ctx, &sig, &model, 0, sig.sort, formula)?;

    // Witness must be cons(42, null) because cdr(x) was UNREAD and must be BASE-CAPPED!
    match ctx.view_adt_term(witness) {
        AdtTermView::Constructor { constructor, args } => {
            assert_eq!(constructor, cons_sym);
            assert_eq!(args.len(), 2);

            // Head argument must be 42
            if let Some(Expr::ArithTerm(head_term)) = args.first() {
                if let ArithTermView::Real(q) = ctx.view_arith_term(*head_term) {
                    assert_eq!(q.to_i64(), Some(42));
                } else {
                    return Err("expected integer literal 42 for head".into());
                }
            } else {
                return Err("missing head argument".into());
            }

            // Tail argument must be null (base capping!)
            if let Some(Expr::AdtTerm(tail_term)) = args.get(1) {
                if let AdtTermView::Const(sym) = ctx.view_adt_term(*tail_term) {
                    assert_eq!(sym, null_sym);
                } else {
                    return Err("expected null for unread tail (base capping)".into());
                }
            } else {
                return Err("missing tail argument".into());
            }
        }
        other => return Err(format!("expected cons constructor, got {other:?}").into()),
    }

    Ok(())
}

#[test]
fn test_adt_selection_nested_selector_unrolling() -> Result<(), Box<dyn std::error::Error>> {
    let mut ctx = Context::<TestCtx>::new();
    let (sig, cons_sym, null_sym, car_sym, cdr_sym, is_cons, _is_null) =
        build_list_signature(&mut ctx)?;

    let x = ctx.mk_adt_var(0, sig.sort);

    // Formula: is_cons(x) && car(x) == 1 && car(cdr(x)) == 2
    let is_cons_f = match ctx.mk_app(is_cons, &[Expr::AdtTerm(x)]) {
        Expr::Formula(f) => f,
        _ => ctx.mk_true(),
    };
    let car_x = match ctx.mk_app(car_sym, &[Expr::AdtTerm(x)]) {
        Expr::ArithTerm(t) => t,
        _ => ctx.mk_zero(),
    };
    let c1 = ctx.mk_int(1);
    let car_eq1 = ctx.mk_eq(car_x, c1);

    let cdr_x = match ctx.mk_app(cdr_sym, &[Expr::AdtTerm(x)]) {
        Expr::AdtTerm(t) => t,
        _ => ctx.mk_adt_app(null_sym, &[]),
    };
    let car_cdr_x = match ctx.mk_app(car_sym, &[Expr::AdtTerm(cdr_x)]) {
        Expr::ArithTerm(t) => t,
        _ => ctx.mk_zero(),
    };
    let c2 = ctx.mk_int(2);
    let car_eq2 = ctx.mk_eq(car_cdr_x, c2);

    let formula = ctx.mk_and(&[is_cons_f, car_eq1, car_eq2]);

    let mut model = AdtModel::new();
    model.set_prop(is_cons, true);
    model.set_term(Expr::ArithTerm(car_x), Expr::ArithTerm(c1));
    model.set_term(Expr::ArithTerm(car_cdr_x), Expr::ArithTerm(c2));

    let witness = select_adt(&mut ctx, &sig, &model, 0, sig.sort, formula)?;

    // Witness must be cons(1, cons(2, null))
    match ctx.view_adt_term(witness) {
        AdtTermView::Constructor { constructor, args } => {
            assert_eq!(constructor, cons_sym);
            if let Some(Expr::AdtTerm(inner_tail)) = args.get(1) {
                match ctx.view_adt_term(*inner_tail) {
                    AdtTermView::Constructor { constructor: inner_ctor, args: inner_args } => {
                        assert_eq!(inner_ctor, cons_sym);
                        // The tail of the inner cons was unread at depth 2, so it must be capped with null!
                        if let Some(Expr::AdtTerm(deep_tail)) = inner_args.get(1) {
                            assert_eq!(ctx.view_adt_term(*deep_tail), AdtTermView::Const(null_sym));
                        } else {
                            return Err("missing deep tail".into());
                        }
                    }
                    other => return Err(format!("expected inner cons, got {other:?}").into()),
                }
            } else {
                return Err("missing outer tail".into());
            }
        }
        other => return Err(format!("expected cons constructor, got {other:?}").into()),
    }

    Ok(())
}

#[test]
fn test_adt_selection_binary_tree_branching() -> Result<(), Box<dyn std::error::Error>> {
    let mut ctx = Context::<TestCtx>::new();
    let tree_sort = ctx.mk_symbol("Tree", Typ::Bool);
    let mut sig = AdtSignature::new(tree_sort, "Tree");

    let elem_typ = TypFo::Int;
    let tree_typ = TypFo::Adt(tree_sort);

    let node_sym = ctx.mk_symbol("node", Typ::Fun(vec![tree_typ, elem_typ, tree_typ], tree_typ));
    let left_sym = ctx.mk_symbol("left", Typ::Fun(vec![tree_typ], tree_typ));
    let val_sym = ctx.mk_symbol("val", Typ::Fun(vec![tree_typ], elem_typ));
    let right_sym = ctx.mk_symbol("right", Typ::Fun(vec![tree_typ], tree_typ));
    let is_node_sym = ctx.mk_symbol("is_node", Typ::Fun(vec![tree_typ], TypFo::Bool));

    let leaf_sym = ctx.mk_symbol("leaf", Typ::Adt(tree_sort));
    let is_leaf_sym = ctx.mk_symbol("is_leaf", Typ::Fun(vec![tree_typ], TypFo::Bool));

    sig.add_constructor(
        node_sym,
        "node",
        vec![tree_typ, elem_typ, tree_typ],
        vec![
            (left_sym, "left".into()),
            (val_sym, "val".into()),
            (right_sym, "right".into()),
        ],
        (is_node_sym, "is_node".into()),
    )?;

    sig.add_constructor(
        leaf_sym,
        "leaf",
        vec![],
        vec![],
        (is_leaf_sym, "is_leaf".into()),
    )?;

    let t = ctx.mk_adt_var(0, tree_sort);

    // Formula: is_node(t) && val(t) == 10
    // left(t) and right(t) are unread! Both must be base-capped with leaf!
    let is_node_f = match ctx.mk_app(is_node_sym, &[Expr::AdtTerm(t)]) {
        Expr::Formula(f) => f,
        _ => ctx.mk_true(),
    };
    let val_t = match ctx.mk_app(val_sym, &[Expr::AdtTerm(t)]) {
        Expr::ArithTerm(term) => term,
        _ => ctx.mk_zero(),
    };
    let c10 = ctx.mk_int(10);
    let val_eq = ctx.mk_eq(val_t, c10);
    let formula = ctx.mk_and(&[is_node_f, val_eq]);

    let mut model = AdtModel::new();
    model.set_prop(is_node_sym, true);
    model.set_term(Expr::ArithTerm(val_t), Expr::ArithTerm(c10));

    let witness = select_adt(&mut ctx, &sig, &model, 0, tree_sort, formula)?;

    // Witness must be node(leaf, 10, leaf)
    match ctx.view_adt_term(witness) {
        AdtTermView::Constructor { constructor, args } => {
            assert_eq!(constructor, node_sym);
            assert_eq!(args.len(), 3);

            // Left child = leaf
            if let Some(Expr::AdtTerm(left_term)) = args.first() {
                assert_eq!(ctx.view_adt_term(*left_term), AdtTermView::Const(leaf_sym));
            } else {
                return Err("missing left child".into());
            }

            // Value = 10
            if let Some(Expr::ArithTerm(val_term)) = args.get(1) {
                if let ArithTermView::Real(q) = ctx.view_arith_term(*val_term) {
                    assert_eq!(q.to_i64(), Some(10));
                } else {
                    return Err("expected integer 10".into());
                }
            } else {
                return Err("missing val".into());
            }

            // Right child = leaf
            if let Some(Expr::AdtTerm(right_term)) = args.get(2) {
                assert_eq!(ctx.view_adt_term(*right_term), AdtTermView::Const(leaf_sym));
            } else {
                return Err("missing right child".into());
            }
        }
        other => return Err(format!("expected node constructor, got {other:?}").into()),
    }

    Ok(())
}

#[test]
fn test_adt_selection_adversarial_tester_clash() -> Result<(), Box<dyn std::error::Error>> {
    let mut ctx = Context::<TestCtx>::new();
    let (sig, _cons_sym, _null_sym, _car_sym, _cdr_sym, is_cons, is_null) =
        build_list_signature(&mut ctx)?;

    let x = ctx.mk_adt_var(0, sig.sort);

    // Formula asserts both testers on x: is_cons(x) && is_null(x)
    let is_cons_f = match ctx.mk_app(is_cons, &[Expr::AdtTerm(x)]) {
        Expr::Formula(f) => f,
        _ => ctx.mk_true(),
    };
    let is_null_f = match ctx.mk_app(is_null, &[Expr::AdtTerm(x)]) {
        Expr::Formula(f) => f,
        _ => ctx.mk_true(),
    };
    let formula = ctx.mk_and(&[is_cons_f, is_null_f]);

    // Pathological model claiming both are true
    let mut model = AdtModel::new();
    model.set_prop(is_cons, true);
    model.set_prop(is_null, true);

    let res = select_adt(&mut ctx, &sig, &model, 0, sig.sort, formula);
    match res {
        Err(SelectionError::TesterClash { var, .. }) => {
            assert_eq!(var, 0);
        }
        other => return Err(format!("expected TesterClash error, got {other:?}").into()),
    }

    Ok(())
}

#[test]
fn test_adt_selection_adversarial_cycle_detection() -> Result<(), Box<dyn std::error::Error>> {
    let mut ctx = Context::<TestCtx>::new();
    let (sig, cons_sym, _null_sym, _car_sym, _cdr_sym, _is_cons, _is_null) =
        build_list_signature(&mut ctx)?;

    // Variable x (index 0)
    let x = ctx.mk_adt_var(0, sig.sort);
    let zero = ctx.mk_zero();

    // Cyclic term: cons(0, x) where x appears inside its own definition!
    let cyclic_cons = ctx.mk_adt_app(cons_sym, &[Expr::ArithTerm(zero), Expr::AdtTerm(x)]);

    // Model assigns x = cons(0, x)
    let mut model = AdtModel::new();
    model.set_var(0, Expr::AdtTerm(cyclic_cons));

    let formula = ctx.mk_true();
    let res = select_adt(&mut ctx, &sig, &model, 0, sig.sort, formula);

    // Since direct equality x = cons(0, x) contains x, occurs-check rejects it and falls back
    // or errors if cycle persists.
    assert!(res.is_ok()); // Fell back safely to base constructor without admitting the cycle!
    let witness = res?;
    assert_ne!(witness, cyclic_cons); // Cycle prevented!

    Ok(())
}

#[test]
fn test_adt_selection_syntactic_guardrail_rejection() -> Result<(), Box<dyn std::error::Error>> {
    let mut ctx = Context::<TestCtx>::new();
    let (sig, cons_sym, _null_sym, _car_sym, _cdr_sym, is_cons, _is_null) =
        build_list_signature(&mut ctx)?;

    // Variable x (index 0) under a universal quantifier:
    // forall x. is_cons(cons(0, x)) -- this nests universally quantified x inside a generative constructor!
    let x = ctx.mk_adt_var(0, sig.sort);
    let zero = ctx.mk_zero();

    let nested_cons = ctx.mk_adt_app(cons_sym, &[Expr::ArithTerm(zero), Expr::AdtTerm(x)]);
    let is_cons_app = ctx.mk_app(is_cons, &[Expr::AdtTerm(nested_cons)]);
    let body = match is_cons_app {
        Expr::Formula(f) => f,
        _ => ctx.mk_true(),
    };
    let forall_f = ctx.mk_forall("x", TypFo::Adt(sig.sort), body);

    let res = validate_adt_fragment(&ctx, &sig, forall_f);
    match res {
        Err(SelectionError::SyntacticGuardrailViolation(msg)) => {
            assert!(msg.contains("universally quantified variable"));
        }
        other => return Err(format!("expected SyntacticGuardrailViolation, got {other:?}").into()),
    }

    Ok(())
}

#[test]
fn test_adt_selection_finite_image_invariance() -> Result<(), Box<dyn std::error::Error>> {
    let mut ctx = Context::<TestCtx>::new();
    let (sig, cons_sym, null_sym, car_sym, _cdr_sym, is_cons, _is_null) =
        build_list_signature(&mut ctx)?;

    let x = ctx.mk_adt_var(0, sig.sort);

    // Formula with fixed read depth 1: is_cons(x) && car(x) == 5
    let is_cons_f = match ctx.mk_app(is_cons, &[Expr::AdtTerm(x)]) {
        Expr::Formula(f) => f,
        _ => ctx.mk_true(),
    };
    let car_x = match ctx.mk_app(car_sym, &[Expr::AdtTerm(x)]) {
        Expr::ArithTerm(t) => t,
        _ => ctx.mk_zero(),
    };
    let c5 = ctx.mk_int(5);
    let car_eq = ctx.mk_eq(car_x, c5);
    let formula = ctx.mk_and(&[is_cons_f, car_eq]);

    // Model 1
    let mut m1 = AdtModel::new();
    m1.set_prop(is_cons, true);
    m1.set_term(Expr::ArithTerm(car_x), Expr::ArithTerm(c5));

    // Model 2: has different unread background evaluations (e.g. dummy variable 999)
    let mut m2 = AdtModel::new();
    m2.set_prop(is_cons, true);
    m2.set_term(Expr::ArithTerm(car_x), Expr::ArithTerm(c5));
    m2.set_var(99, Expr::ArithTerm(ctx.mk_int(999)));

    // Model 3: another model
    let mut m3 = AdtModel::new();
    m3.set_prop(is_cons, true);
    m3.set_term(Expr::ArithTerm(car_x), Expr::ArithTerm(c5));
    m3.set_var(100, Expr::Formula(ctx.mk_true()));

    let w1 = select_adt(&mut ctx, &sig, &m1, 0, sig.sort, formula)?;
    let w2 = select_adt(&mut ctx, &sig, &m2, 0, sig.sort, formula)?;
    let w3 = select_adt(&mut ctx, &sig, &m3, 0, sig.sort, formula)?;

    // All three models MUST produce the EXACT same witness term cons(5, null)
    assert_eq!(w1, w2);
    assert_eq!(w2, w3);

    let null_term = ctx.mk_adt_app(null_sym, &[]);
    let expected = ctx.mk_adt_app(cons_sym, &[Expr::ArithTerm(c5), Expr::AdtTerm(null_term)]);
    assert_eq!(w1, expected);

    Ok(())
}
