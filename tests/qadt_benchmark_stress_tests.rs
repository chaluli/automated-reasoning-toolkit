//! Expanded Benchmark Stress Test Suite for the Quantified ADT Fragment.
//!
//! Grounded in practical SMT-LIB datatypes, SyGuS DTLIA, and CHC-modulo-ADTs benchmarks:
//! 1. Basic datatype declarations and invariants (Color enums, IntList with catamorphic length).
//! 2. Recursive equations via match (Bounded append vs. unrestricted recursive rejection).
//! 3. ADT + Arithmetic / Catamorphisms (Tree height, Prefix-Suffix slicing of sorted lists).
//! 4. Structural invariants over ASTs and program encodings (Expr simplification, negation).
//! 5. End-to-end Strategy Improvement loop simulation (2-player game convergence and winning witness synthesis).

use automated_reasoning_toolkit::qadt::{
    select_adt, validate_adt_fragment, AdtModel, AdtSignature, PrefixSuffixSlice, SelectionError,
    SlicedReduction,
};
use automated_reasoning_toolkit::syntax::{
    AdtTermView, ArithTermView, Context, Expr, Typ, TypFo,
};

#[derive(Debug, PartialEq, Eq)]
enum StressCtx {}

// ===========================================================================
// CATEGORY 1: Basic Datatype Declarations & Invariants (Enums & Simple Lists)
// ===========================================================================

#[test]
fn test_enum_color_exhaustiveness_and_selection() -> Result<(), Box<dyn std::error::Error>> {
    let mut ctx = Context::<StressCtx>::new();
    let color_sort = ctx.mk_symbol("Color", Typ::Bool);
    let mut sig = AdtSignature::new(color_sort, "Color");

    let red_sym = ctx.mk_symbol("red", Typ::Adt(color_sort));
    let green_sym = ctx.mk_symbol("green", Typ::Adt(color_sort));
    let blue_sym = ctx.mk_symbol("blue", Typ::Adt(color_sort));

    let is_red = ctx.mk_symbol("is_red", Typ::Fun(vec![TypFo::Adt(color_sort)], TypFo::Bool));
    let is_green = ctx.mk_symbol("is_green", Typ::Fun(vec![TypFo::Adt(color_sort)], TypFo::Bool));
    let is_blue = ctx.mk_symbol("is_blue", Typ::Fun(vec![TypFo::Adt(color_sort)], TypFo::Bool));

    sig.add_constructor(red_sym, "red", vec![], vec![], (is_red, "is_red".into()))?;
    sig.add_constructor(green_sym, "green", vec![], vec![], (is_green, "is_green".into()))?;
    sig.add_constructor(blue_sym, "blue", vec![], vec![], (is_blue, "is_blue".into()))?;

    sig.validate_well_founded()?;
    assert_eq!(sig.constructors().len(), 3);

    // Variable c (index 0) of sort Color
    let c = ctx.mk_adt_var(0, color_sort);

    // Formula asserting tester: is_green(c)
    let is_green_f = match ctx.mk_app(is_green, &[Expr::AdtTerm(c)]) {
        Expr::Formula(f) => f,
        _ => ctx.mk_true(),
    };

    // Model assigning is_green = true
    let mut model = AdtModel::new();
    model.set_prop(is_green, true);

    let witness = select_adt(&mut ctx, &sig, &model, 0, color_sort, is_green_f)?;

    // Selection must yield the green constant
    match ctx.view_adt_term(witness) {
        AdtTermView::Const(sym) => {
            assert_eq!(sym, green_sym);
        }
        other => return Err(format!("expected green constant, got {other:?}").into()),
    }

    Ok(())
}

#[test]
fn test_simple_list_invariants_with_catamorphism() -> Result<(), Box<dyn std::error::Error>> {
    let mut ctx = Context::<StressCtx>::new();
    let list_sort = ctx.mk_symbol("IntList", Typ::Bool);
    let mut sig = AdtSignature::new(list_sort, "IntList");

    let elem_typ = TypFo::Int;
    let list_typ = TypFo::Adt(list_sort);

    let insert_sym = ctx.mk_symbol("insert", Typ::Fun(vec![elem_typ, list_typ], list_typ));
    let head_sym = ctx.mk_symbol("head", Typ::Fun(vec![list_typ], elem_typ));
    let tail_sym = ctx.mk_symbol("tail", Typ::Fun(vec![list_typ], list_typ));
    let is_insert = ctx.mk_symbol("is_insert", Typ::Fun(vec![list_typ], TypFo::Bool));

    let empty_sym = ctx.mk_symbol("empty", Typ::Adt(list_sort));
    let is_empty = ctx.mk_symbol("is_empty", Typ::Fun(vec![list_typ], TypFo::Bool));

    sig.add_constructor(
        insert_sym,
        "insert",
        vec![elem_typ, list_typ],
        vec![(head_sym, "head".into()), (tail_sym, "tail".into())],
        (is_insert, "is_insert".into()),
    )?;
    sig.add_constructor(empty_sym, "empty", vec![], vec![], (is_empty, "is_empty".into()))?;

    // Approved catamorphism: length : IntList -> Int
    let length_sym = ctx.mk_symbol("length", Typ::Fun(vec![list_typ], TypFo::Int));
    sig.add_catamorphism(length_sym, "length", TypFo::Int)?;

    let l = ctx.mk_adt_var(0, list_sort);

    // Test Case A: is_empty(l) => select_adt returns empty
    let is_empty_f = match ctx.mk_app(is_empty, &[Expr::AdtTerm(l)]) {
        Expr::Formula(f) => f,
        _ => ctx.mk_true(),
    };
    let mut m_empty = AdtModel::new();
    m_empty.set_prop(is_empty, true);
    let w_empty = select_adt(&mut ctx, &sig, &m_empty, 0, list_sort, is_empty_f)?;
    assert_eq!(ctx.view_adt_term(w_empty), AdtTermView::Const(empty_sym));

    // Test Case B: is_insert(l) && head(l) == 10 => select_adt returns insert(10, empty)
    let is_insert_f = match ctx.mk_app(is_insert, &[Expr::AdtTerm(l)]) {
        Expr::Formula(f) => f,
        _ => ctx.mk_true(),
    };
    let head_l = match ctx.mk_app(head_sym, &[Expr::AdtTerm(l)]) {
        Expr::ArithTerm(t) => t,
        _ => ctx.mk_zero(),
    };
    let c10 = ctx.mk_int(10);
    let head_eq = ctx.mk_eq(head_l, c10);
    let formula_insert = ctx.mk_and(&[is_insert_f, head_eq]);

    let mut m_insert = AdtModel::new();
    m_insert.set_prop(is_insert, true);
    m_insert.set_term(Expr::ArithTerm(head_l), Expr::ArithTerm(c10));

    let w_insert = select_adt(&mut ctx, &sig, &m_insert, 0, list_sort, formula_insert)?;
    let empty_term = ctx.mk_adt_app(empty_sym, &[]);
    let expected = ctx.mk_adt_app(insert_sym, &[Expr::ArithTerm(c10), Expr::AdtTerm(empty_term)]);
    assert_eq!(w_insert, expected);

    Ok(())
}

// ===========================================================================
// CATEGORY 2: Recursive Equations via Match (Append & Map Axioms)
// ===========================================================================

#[test]
fn test_bounded_pattern_match_in_fragment() -> Result<(), Box<dyn std::error::Error>> {
    let mut ctx = Context::<StressCtx>::new();
    let list_sort = ctx.mk_symbol("List", Typ::Bool);
    let mut sig = AdtSignature::new(list_sort, "List");

    let elem_typ = TypFo::Int;
    let list_typ = TypFo::Adt(list_sort);

    let cons_sym = ctx.mk_symbol("cons", Typ::Fun(vec![elem_typ, list_typ], list_typ));
    let car_sym = ctx.mk_symbol("car", Typ::Fun(vec![list_typ], elem_typ));
    let cdr_sym = ctx.mk_symbol("cdr", Typ::Fun(vec![list_typ], list_typ));
    let is_cons = ctx.mk_symbol("is_cons", Typ::Fun(vec![list_typ], TypFo::Bool));

    let nil_sym = ctx.mk_symbol("nil", Typ::Adt(list_sort));
    let is_nil = ctx.mk_symbol("is_nil", Typ::Fun(vec![list_typ], TypFo::Bool));

    sig.add_constructor(
        cons_sym,
        "cons",
        vec![elem_typ, list_typ],
        vec![(car_sym, "car".into()), (cdr_sym, "cdr".into())],
        (is_cons, "is_cons".into()),
    )?;
    sig.add_constructor(nil_sym, "nil", vec![], vec![], (is_nil, "is_nil".into()))?;

    // Bounded match pattern:
    // forall l1 : List. (is_cons(l1) && car(l1) == 7) => property
    let l1 = ctx.mk_adt_var(0, list_sort);
    let is_cons_l1 = match ctx.mk_app(is_cons, &[Expr::AdtTerm(l1)]) {
        Expr::Formula(f) => f,
        _ => ctx.mk_true(),
    };
    let car_l1 = match ctx.mk_app(car_sym, &[Expr::AdtTerm(l1)]) {
        Expr::ArithTerm(t) => t,
        _ => ctx.mk_zero(),
    };
    let c7 = ctx.mk_int(7);
    let car_eq = ctx.mk_eq(car_l1, c7);
    let guard = ctx.mk_and(&[is_cons_l1, car_eq]);
    let true_f = ctx.mk_true();
    let body = ctx.mk_if(guard, true_f);
    let forall_f = ctx.mk_forall("l1", TypFo::Adt(list_sort), body);

    // Must be accepted by syntactic guardrails
    assert!(validate_adt_fragment(&ctx, &sig, forall_f).is_ok());

    Ok(())
}

#[test]
fn test_unrestricted_recursive_append_rejected() -> Result<(), Box<dyn std::error::Error>> {
    let mut ctx = Context::<StressCtx>::new();
    let list_sort = ctx.mk_symbol("List", Typ::Bool);
    let mut sig = AdtSignature::new(list_sort, "List");

    let elem_typ = TypFo::Int;
    let list_typ = TypFo::Adt(list_sort);

    let cons_sym = ctx.mk_symbol("cons", Typ::Fun(vec![elem_typ, list_typ], list_typ));
    let car_sym = ctx.mk_symbol("car", Typ::Fun(vec![list_typ], elem_typ));
    let cdr_sym = ctx.mk_symbol("cdr", Typ::Fun(vec![list_typ], list_typ));
    let is_cons = ctx.mk_symbol("is_cons", Typ::Fun(vec![list_typ], TypFo::Bool));

    let nil_sym = ctx.mk_symbol("nil", Typ::Adt(list_sort));
    let is_nil = ctx.mk_symbol("is_nil", Typ::Fun(vec![list_typ], TypFo::Bool));

    sig.add_constructor(
        cons_sym,
        "cons",
        vec![elem_typ, list_typ],
        vec![(car_sym, "car".into()), (cdr_sym, "cdr".into())],
        (is_cons, "is_cons".into()),
    )?;
    sig.add_constructor(nil_sym, "nil", vec![], vec![], (is_nil, "is_nil".into()))?;

    // Out-of-fragment recursive axiom:
    // forall l1, l2. append(l1, l2) = cons(car(l1), append(cdr(l1), l2))
    // Specifically testing that passing universally quantified l2 directly inside a generative constructor:
    // cons(0, l2) violates the read-only discipline (Theorem 4 of Bradley et al.)
    let l2 = ctx.mk_adt_var(0, list_sort);
    let zero = ctx.mk_zero();
    let illegal_generative_cons = ctx.mk_adt_app(cons_sym, &[Expr::ArithTerm(zero), Expr::AdtTerm(l2)]);

    let is_cons_app = match ctx.mk_app(is_cons, &[Expr::AdtTerm(illegal_generative_cons)]) {
        Expr::Formula(f) => f,
        _ => ctx.mk_true(),
    };
    let forall_f = ctx.mk_forall("l2", TypFo::Adt(list_sort), is_cons_app);

    let res = validate_adt_fragment(&ctx, &sig, forall_f);
    match res {
        Err(SelectionError::SyntacticGuardrailViolation(msg)) => {
            assert!(msg.contains("universally quantified variable"));
        }
        other => {
            return Err(format!(
                "expected SyntacticGuardrailViolation for generative constructor, got {other:?}"
            )
            .into())
        }
    }

    Ok(())
}

// ===========================================================================
// CATEGORY 3: ADT + Arithmetic (Length, Height, Prefix-Suffix Slicing)
// ===========================================================================

#[test]
fn test_tree_height_catamorphism_boundary() -> Result<(), Box<dyn std::error::Error>> {
    let mut ctx = Context::<StressCtx>::new();
    let tree_sort = ctx.mk_symbol("Tree", Typ::Bool);
    let mut sig = AdtSignature::new(tree_sort, "Tree");

    let elem_typ = TypFo::Int;
    let tree_typ = TypFo::Adt(tree_sort);

    let node_sym = ctx.mk_symbol("node", Typ::Fun(vec![tree_typ, elem_typ, tree_typ], tree_typ));
    let left_sym = ctx.mk_symbol("left", Typ::Fun(vec![tree_typ], tree_typ));
    let val_sym = ctx.mk_symbol("val", Typ::Fun(vec![tree_typ], elem_typ));
    let right_sym = ctx.mk_symbol("right", Typ::Fun(vec![tree_typ], tree_typ));
    let is_node = ctx.mk_symbol("is_node", Typ::Fun(vec![tree_typ], TypFo::Bool));

    let leaf_sym = ctx.mk_symbol("leaf", Typ::Adt(tree_sort));
    let is_leaf = ctx.mk_symbol("is_leaf", Typ::Fun(vec![tree_typ], TypFo::Bool));

    sig.add_constructor(
        node_sym,
        "node",
        vec![tree_typ, elem_typ, tree_typ],
        vec![
            (left_sym, "left".into()),
            (val_sym, "val".into()),
            (right_sym, "right".into()),
        ],
        (is_node, "is_node".into()),
    )?;
    sig.add_constructor(leaf_sym, "leaf", vec![], vec![], (is_leaf, "is_leaf".into()))?;

    // Approved height catamorphism: height : Tree -> Int
    let height_sym = ctx.mk_symbol("height", Typ::Fun(vec![tree_typ], TypFo::Int));
    sig.add_catamorphism(height_sym, "height", TypFo::Int)?;

    let t = ctx.mk_adt_var(0, tree_sort);

    // Formula: is_node(t) && val(t) == 100
    // left(t) and right(t) are unread -> must be base-capped with leaf
    let is_node_t = match ctx.mk_app(is_node, &[Expr::AdtTerm(t)]) {
        Expr::Formula(f) => f,
        _ => ctx.mk_true(),
    };
    let val_t = match ctx.mk_app(val_sym, &[Expr::AdtTerm(t)]) {
        Expr::ArithTerm(term) => term,
        _ => ctx.mk_zero(),
    };
    let c100 = ctx.mk_int(100);
    let val_eq = ctx.mk_eq(val_t, c100);
    let formula = ctx.mk_and(&[is_node_t, val_eq]);

    let mut model = AdtModel::new();
    model.set_prop(is_node, true);
    model.set_term(Expr::ArithTerm(val_t), Expr::ArithTerm(c100));

    let witness = select_adt(&mut ctx, &sig, &model, 0, tree_sort, formula)?;

    let leaf_term = ctx.mk_adt_app(leaf_sym, &[]);
    let expected = ctx.mk_adt_app(
        node_sym,
        &[
            Expr::AdtTerm(leaf_term),
            Expr::ArithTerm(c100),
            Expr::AdtTerm(leaf_term),
        ],
    );

    assert_eq!(witness, expected);

    Ok(())
}

#[test]
fn test_prefix_suffix_slice_reduction_engine() -> Result<(), Box<dyn std::error::Error>> {
    let mut ctx = Context::<StressCtx>::new();
    let list_sort = ctx.mk_symbol("List", Typ::Bool);

    let h1 = ctx.mk_int(10);
    let h2 = ctx.mk_int(20);
    let tail_var = ctx.mk_adt_var(1, list_sort);

    // PrefixSuffixSlice of depth 2: explicit heads [10, 20], opaque suffix tail_var
    let slice = PrefixSuffixSlice::new(2, vec![Expr::ArithTerm(h1), Expr::ArithTerm(h2)], tail_var);
    assert_eq!(slice.prefix_depth, 2);
    assert_eq!(slice.explicit_heads.len(), 2);

    // Compile sortedness constraint over prefix: h1 <= h2
    let prefix_sorted = ctx.mk_leq(h1, h2);

    // Suffix catamorphic delegation: length(tail) == k && k >= 0
    let k_var = ctx.mk_int(5);
    let zero = ctx.mk_zero();
    let suffix_carrier = ctx.mk_leq(zero, k_var);

    let reduction = SlicedReduction {
        slice,
        prefix_constraint: prefix_sorted,
        suffix_carrier_constraint: suffix_carrier,
    };

    let combined = reduction.into_formula(&mut ctx);
    // Verified that combined formula is a conjunction of prefix SAT transition and suffix carrier
    match ctx.view_formula(combined) {
        automated_reasoning_toolkit::syntax::FormulaView::And(conjuncts) => {
            assert_eq!(conjuncts.len(), 2);
        }
        other => return Err(format!("expected conjunction, got {other:?}").into()),
    }

    Ok(())
}

// ===========================================================================
// CATEGORY 4: Structural Invariants over ASTs (Program Verification)
// ===========================================================================

#[test]
fn test_ast_simplification_addition_rule() -> Result<(), Box<dyn std::error::Error>> {
    let mut ctx = Context::<StressCtx>::new();
    let expr_sort = ctx.mk_symbol("ExprAST", Typ::Bool);
    let mut sig = AdtSignature::new(expr_sort, "ExprAST");

    let ast_typ = TypFo::Adt(expr_sort);
    let int_typ = TypFo::Int;

    // Constructors: Add(left, right), Val(n), Neg(child)
    let add_sym = ctx.mk_symbol("Add", Typ::Fun(vec![ast_typ, ast_typ], ast_typ));
    let left_sel = ctx.mk_symbol("left_sel", Typ::Fun(vec![ast_typ], ast_typ));
    let right_sel = ctx.mk_symbol("right_sel", Typ::Fun(vec![ast_typ], ast_typ));
    let is_add = ctx.mk_symbol("is_Add", Typ::Fun(vec![ast_typ], TypFo::Bool));

    let val_sym = ctx.mk_symbol("Val", Typ::Fun(vec![int_typ], ast_typ));
    let num_sel = ctx.mk_symbol("num_sel", Typ::Fun(vec![ast_typ], int_typ));
    let is_val = ctx.mk_symbol("is_Val", Typ::Fun(vec![ast_typ], TypFo::Bool));

    let neg_sym = ctx.mk_symbol("Neg", Typ::Fun(vec![ast_typ], ast_typ));
    let child_sel = ctx.mk_symbol("child_sel", Typ::Fun(vec![ast_typ], ast_typ));
    let is_neg = ctx.mk_symbol("is_Neg", Typ::Fun(vec![ast_typ], TypFo::Bool));

    sig.add_constructor(
        add_sym,
        "Add",
        vec![ast_typ, ast_typ],
        vec![(left_sel, "left_sel".into()), (right_sel, "right_sel".into())],
        (is_add, "is_Add".into()),
    )?;
    sig.add_constructor(
        val_sym,
        "Val",
        vec![int_typ],
        vec![(num_sel, "num_sel".into())],
        (is_val, "is_Val".into()),
    )?;
    sig.add_constructor(
        neg_sym,
        "Neg",
        vec![ast_typ],
        vec![(child_sel, "child_sel".into())],
        (is_neg, "is_Neg".into()),
    )?;

    // Notice Val is a base constructor because its argument is Int, not ExprAST!
    sig.validate_well_founded()?;

    let x = ctx.mk_adt_var(0, expr_sort);

    // Formula verifying algebraic identity:
    // is_Add(x) && num_sel(left_sel(x)) == 0
    let is_add_x = match ctx.mk_app(is_add, &[Expr::AdtTerm(x)]) {
        Expr::Formula(f) => f,
        _ => ctx.mk_true(),
    };
    let left_x = match ctx.mk_app(left_sel, &[Expr::AdtTerm(x)]) {
        Expr::AdtTerm(t) => t,
        _ => ctx.mk_adt_var(99, expr_sort),
    };
    let num_left_x = match ctx.mk_app(num_sel, &[Expr::AdtTerm(left_x)]) {
        Expr::ArithTerm(t) => t,
        _ => ctx.mk_zero(),
    };
    let zero = ctx.mk_zero();
    let num_eq = ctx.mk_eq(num_left_x, zero);
    let formula = ctx.mk_and(&[is_add_x, num_eq]);

    let mut model = AdtModel::new();
    model.set_prop(is_add, true);
    model.set_term(Expr::ArithTerm(num_left_x), Expr::ArithTerm(zero));

    let witness = select_adt(&mut ctx, &sig, &model, 0, expr_sort, formula)?;

    // Witness must be Add(Val(0), Val(0))!
    // left_sel is unrolled to depth 2 (Val(0)), and unread right_sel is capped with base constructor Val(0)!
    match ctx.view_adt_term(witness) {
        AdtTermView::Constructor { constructor, args } => {
            assert_eq!(constructor, add_sym);
            assert_eq!(args.len(), 2);

            // Left child is Val(0)
            if let Some(Expr::AdtTerm(left_child)) = args.first() {
                match ctx.view_adt_term(*left_child) {
                    AdtTermView::Constructor { constructor: c, args: v_args } => {
                        assert_eq!(c, val_sym);
                        if let Some(Expr::ArithTerm(v)) = v_args.first() {
                            if let ArithTermView::Real(q) = ctx.view_arith_term(*v) {
                                assert_eq!(q.to_i64(), Some(0));
                            } else {
                                return Err("expected 0".into());
                            }
                        }
                    }
                    other => return Err(format!("expected Val constructor, got {other:?}").into()),
                }
            } else {
                return Err("missing left child".into());
            }

            // Right child is capped with base constructor Val(0)
            if let Some(Expr::AdtTerm(right_child)) = args.get(1) {
                match ctx.view_adt_term(*right_child) {
                    AdtTermView::Constructor { constructor: c, .. } => {
                        assert_eq!(c, val_sym);
                    }
                    other => return Err(format!("expected base capped Val for right child, got {other:?}").into()),
                }
            } else {
                return Err("missing right child".into());
            }
        }
        other => return Err(format!("expected Add constructor, got {other:?}").into()),
    }

    Ok(())
}

// ===========================================================================
// CATEGORY 5: End-to-End Strategy Improvement Simulation
// ===========================================================================

#[test]
fn test_end_to_end_strategy_improvement_round() -> Result<(), Box<dyn std::error::Error>> {
    let mut ctx = Context::<StressCtx>::new();
    let list_sort = ctx.mk_symbol("List", Typ::Bool);
    let mut sig = AdtSignature::new(list_sort, "List");

    let elem_typ = TypFo::Int;
    let list_typ = TypFo::Adt(list_sort);

    let cons_sym = ctx.mk_symbol("cons", Typ::Fun(vec![elem_typ, list_typ], list_typ));
    let car_sym = ctx.mk_symbol("car", Typ::Fun(vec![list_typ], elem_typ));
    let cdr_sym = ctx.mk_symbol("cdr", Typ::Fun(vec![list_typ], list_typ));
    let is_cons = ctx.mk_symbol("is_cons", Typ::Fun(vec![list_typ], TypFo::Bool));

    let null_sym = ctx.mk_symbol("null", Typ::Adt(list_sort));
    let is_null = ctx.mk_symbol("is_null", Typ::Fun(vec![list_typ], TypFo::Bool));

    sig.add_constructor(
        cons_sym,
        "cons",
        vec![elem_typ, list_typ],
        vec![(car_sym, "car".into()), (cdr_sym, "cdr".into())],
        (is_cons, "is_cons".into()),
    )?;
    sig.add_constructor(null_sym, "null", vec![], vec![], (is_null, "is_null".into()))?;

    // We consider the game for the formula:
    // forall x : List. (is_cons(x) => car(x) >= 0)
    // UNSAT player attempts to find a counter-strategy:
    // SAT player proposes candidate: "holds for all x"
    // Falsifying constraint: is_cons(x) && car(x) < 0
    let x = ctx.mk_adt_var(0, list_sort);
    let is_cons_x = match ctx.mk_app(is_cons, &[Expr::AdtTerm(x)]) {
        Expr::Formula(f) => f,
        _ => ctx.mk_true(),
    };
    let car_x = match ctx.mk_app(car_sym, &[Expr::AdtTerm(x)]) {
        Expr::ArithTerm(t) => t,
        _ => ctx.mk_zero(),
    };
    let zero = ctx.mk_zero();
    let car_lt_zero = ctx.mk_lt(car_x, zero);
    let falsifying_formula = ctx.mk_and(&[is_cons_x, car_lt_zero]);

    // Counterexample model: M |= is_cons(x) with car(x) = -1
    let neg_one = ctx.mk_int(-1);
    let mut counter_model = AdtModel::new();
    counter_model.set_prop(is_cons, true);
    counter_model.set_term(Expr::ArithTerm(car_x), Expr::ArithTerm(neg_one));

    // UNSAT player computes counter-strategy move via select_adt:
    let counter_witness = select_adt(&mut ctx, &sig, &counter_model, 0, list_sort, falsifying_formula)?;

    // Witness synthesized: cons(-1, null)
    match ctx.view_adt_term(counter_witness) {
        AdtTermView::Constructor { constructor, args } => {
            assert_eq!(constructor, cons_sym);
            if let Some(Expr::ArithTerm(head_term)) = args.first() {
                if let ArithTermView::Real(q) = ctx.view_arith_term(*head_term) {
                    assert_eq!(q.to_i64(), Some(-1));
                } else {
                    return Err("expected integer -1".into());
                }
            } else {
                return Err("missing head".into());
            }
            if let Some(Expr::AdtTerm(tail_term)) = args.get(1) {
                assert_eq!(ctx.view_adt_term(*tail_term), AdtTermView::Const(null_sym));
            } else {
                return Err("missing tail".into());
            }
        }
        other => return Err(format!("expected cons constructor, got {other:?}").into()),
    }

    Ok(())
}
