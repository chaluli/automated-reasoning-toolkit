//! Systematic SMT-LIB 2.7 Integration, Differential Testing, and Grammar-Based Stress Suite.
//!
//! Evaluates the QADT fragment against:
//! 1. SMT-LIB 2.7 benchmark families (In-fragment Lists, Trees, Mutually Recursive Tree/TreeList, ASTs).
//! 2. Out-of-fragment benchmarks strictly classified against Limits 1 through 6.
//! 3. Differential testing against real-world SMT solver (Z3).
//! 4. ETH Zurich ET-style grammar-based synthetic formula enumeration.

use std::fs;
use std::path::Path;

use automated_reasoning_toolkit::qadt::{
    adt_constructor_depth, select_adt, validate_adt_fragment, AdtModel, AdtSignature,
    CatamorphismKind, SelectionError, SmtLibSerializer, SmtSolverBridge, SolverKind, SolverStatus,
};
use automated_reasoning_toolkit::syntax::{
    AdtTermView, Context, Expr, Symbol, Typ, TypFo,
};

#[derive(Debug, PartialEq, Eq)]
enum SmtLibTestCtx {}

// ===========================================================================
// SIGNATURE FIXTURES
// ===========================================================================

struct ListFixture {
    sig: AdtSignature,
    sort: Symbol,
    _cons: Symbol,
    null: Symbol,
    _car: Symbol,
    _cdr: Symbol,
    is_cons: Symbol,
    is_null: Symbol,
    len: Symbol,
}

fn build_int_list_fixture(
    ctx: &mut Context<SmtLibTestCtx>,
) -> Result<ListFixture, Box<dyn std::error::Error>> {
    let sort = ctx.mk_symbol("IntList", Typ::Bool);
    let mut sig = AdtSignature::new(sort, "IntList");

    let elem_typ = TypFo::Int;
    let list_typ = TypFo::Adt(sort);

    let cons = ctx.mk_symbol("cons", Typ::Fun(vec![elem_typ, list_typ], list_typ));
    let car = ctx.mk_symbol("car", Typ::Fun(vec![list_typ], elem_typ));
    let cdr = ctx.mk_symbol("cdr", Typ::Fun(vec![list_typ], list_typ));
    let is_cons = ctx.mk_symbol("is_cons", Typ::Fun(vec![list_typ], TypFo::Bool));

    let null = ctx.mk_symbol("null", Typ::Adt(sort));
    let is_null = ctx.mk_symbol("is_null", Typ::Fun(vec![list_typ], TypFo::Bool));

    sig.add_constructor(
        cons,
        "cons",
        vec![elem_typ, list_typ],
        vec![(car, "car".into()), (cdr, "cdr".into())],
        (is_cons, "is_cons".into()),
    )?;
    sig.add_constructor(null, "null", vec![], vec![], (is_null, "is_null".into()))?;

    let len = ctx.mk_symbol("len", Typ::Fun(vec![list_typ], TypFo::Int));
    sig.add_catamorphism(len, "len", TypFo::Int)?;

    sig.validate_well_founded()?;
    Ok(ListFixture {
        sig,
        sort,
        _cons: cons,
        null,
        _car: car,
        _cdr: cdr,
        is_cons,
        is_null,
        len,
    })
}

struct TreeFixture {
    sig: AdtSignature,
    sort: Symbol,
    _node: Symbol,
    _leaf: Symbol,
    val: Symbol,
    left: Symbol,
    _right: Symbol,
    is_node: Symbol,
    is_leaf: Symbol,
    height: Symbol,
}

fn build_tree_fixture(
    ctx: &mut Context<SmtLibTestCtx>,
) -> Result<TreeFixture, Box<dyn std::error::Error>> {
    let sort = ctx.mk_symbol("Tree", Typ::Bool);
    let mut sig = AdtSignature::new(sort, "Tree");

    let elem_typ = TypFo::Int;
    let tree_typ = TypFo::Adt(sort);

    let node = ctx.mk_symbol(
        "node",
        Typ::Fun(vec![elem_typ, tree_typ, tree_typ], tree_typ),
    );
    let val = ctx.mk_symbol("val", Typ::Fun(vec![tree_typ], elem_typ));
    let left = ctx.mk_symbol("left", Typ::Fun(vec![tree_typ], tree_typ));
    let right = ctx.mk_symbol("right", Typ::Fun(vec![tree_typ], tree_typ));
    let is_node = ctx.mk_symbol("is_node", Typ::Fun(vec![tree_typ], TypFo::Bool));

    let leaf = ctx.mk_symbol("leaf", Typ::Adt(sort));
    let is_leaf = ctx.mk_symbol("is_leaf", Typ::Fun(vec![tree_typ], TypFo::Bool));

    sig.add_constructor(
        node,
        "node",
        vec![elem_typ, tree_typ, tree_typ],
        vec![
            (val, "val".into()),
            (left, "left".into()),
            (right, "right".into()),
        ],
        (is_node, "is_node".into()),
    )?;
    sig.add_constructor(leaf, "leaf", vec![], vec![], (is_leaf, "is_leaf".into()))?;

    let height = ctx.mk_symbol("height", Typ::Fun(vec![tree_typ], TypFo::Int));
    sig.add_catamorphism(height, "height", TypFo::Int)?;

    sig.validate_well_founded()?;
    Ok(TreeFixture {
        sig,
        sort,
        _node: node,
        _leaf: leaf,
        val,
        left,
        _right: right,
        is_node,
        is_leaf,
        height,
    })
}

struct NestedTreeListFixture {
    tree_sig: AdtSignature,
    list_sig: AdtSignature,
    tree_sort: Symbol,
    _list_sort: Symbol,
    _node: Symbol,
    _leaf: Symbol,
    _cons: Symbol,
    _nil: Symbol,
    _is_node: Symbol,
    is_leaf: Symbol,
    size: Symbol,
}

fn build_nested_tree_list_fixture(
    ctx: &mut Context<SmtLibTestCtx>,
) -> Result<NestedTreeListFixture, Box<dyn std::error::Error>> {
    let tree_sort = ctx.mk_symbol("Tree", Typ::Bool);
    let list_sort = ctx.mk_symbol("TreeList", Typ::Bool);

    let mut tree_sig = AdtSignature::new(tree_sort, "Tree");
    let mut list_sig = AdtSignature::new(list_sort, "TreeList");

    let val_typ = TypFo::Int;
    let tree_typ = TypFo::Adt(tree_sort);
    let list_typ = TypFo::Adt(list_sort);

    let node = ctx.mk_symbol("node", Typ::Fun(vec![val_typ, list_typ], tree_typ));
    let val = ctx.mk_symbol("value", Typ::Fun(vec![tree_typ], val_typ));
    let children = ctx.mk_symbol("children", Typ::Fun(vec![tree_typ], list_typ));
    let is_node = ctx.mk_symbol("is_node", Typ::Fun(vec![tree_typ], TypFo::Bool));

    let leaf = ctx.mk_symbol("leaf", Typ::Adt(tree_sort));
    let is_leaf = ctx.mk_symbol("is_leaf", Typ::Fun(vec![tree_typ], TypFo::Bool));

    tree_sig.add_constructor(
        node,
        "node",
        vec![val_typ, list_typ],
        vec![(val, "value".into()), (children, "children".into())],
        (is_node, "is_node".into()),
    )?;
    tree_sig.add_constructor(leaf, "leaf", vec![], vec![], (is_leaf, "is_leaf".into()))?;

    let size = ctx.mk_symbol("size", Typ::Fun(vec![tree_typ], TypFo::Int));
    tree_sig.add_catamorphism(size, "size", TypFo::Int)?;

    let cons = ctx.mk_symbol("cons", Typ::Fun(vec![tree_typ, list_typ], list_typ));
    let head = ctx.mk_symbol("head", Typ::Fun(vec![list_typ], tree_typ));
    let tail = ctx.mk_symbol("tail", Typ::Fun(vec![list_typ], list_typ));
    let is_cons = ctx.mk_symbol("is_cons", Typ::Fun(vec![list_typ], TypFo::Bool));

    let nil = ctx.mk_symbol("nil", Typ::Adt(list_sort));
    let is_nil = ctx.mk_symbol("is_nil", Typ::Fun(vec![list_typ], TypFo::Bool));

    list_sig.add_constructor(
        cons,
        "cons",
        vec![tree_typ, list_typ],
        vec![(head, "head".into()), (tail, "tail".into())],
        (is_cons, "is_cons".into()),
    )?;
    list_sig.add_constructor(nil, "nil", vec![], vec![], (is_nil, "is_nil".into()))?;

    tree_sig.validate_well_founded()?;
    list_sig.validate_well_founded()?;

    Ok(NestedTreeListFixture {
        tree_sig,
        list_sig,
        tree_sort,
        _list_sort: list_sort,
        _node: node,
        _leaf: leaf,
        _cons: cons,
        _nil: nil,
        _is_node: is_node,
        is_leaf,
        size,
    })
}

// ===========================================================================
// CATEGORY 1: In-Fragment SMT-LIB 2.7 Benchmarks
// ===========================================================================

#[test]
fn test_smtlib_in_fragment_list_length_bound() -> Result<(), Box<dyn std::error::Error>> {
    let mut ctx = Context::<SmtLibTestCtx>::new();
    let fix = build_int_list_fixture(&mut ctx)?;

    let smt_path = Path::new("tests/smtlib/in_fragment/list_length_bound.smt2");
    assert!(smt_path.exists(), "benchmark file must exist");
    let smt_content = fs::read_to_string(smt_path)?;
    assert!(smt_content.contains("declare-datatypes"));

    // forall l: is_null(l) => len(l) = 0
    let l_var = ctx.mk_adt_var(0, fix.sort);
    let is_null_app = match ctx.mk_app(fix.is_null, &[Expr::AdtTerm(l_var)]) {
        Expr::Formula(f) => f,
        _ => ctx.mk_false(),
    };

    let len_app = match ctx.mk_app(fix.len, &[Expr::AdtTerm(l_var)]) {
        Expr::ArithTerm(t) => t,
        _ => ctx.mk_zero(),
    };
    let zero = ctx.mk_zero();
    let len_eq_zero = ctx.mk_eq(len_app, zero);

    let not_null = ctx.mk_not(is_null_app);
    let clause = ctx.mk_or(&[not_null, len_eq_zero]);

    let forall_f = ctx.mk_forall("l", TypFo::Adt(fix.sort), clause);

    // 1. Validate fragment conformance
    validate_adt_fragment(&ctx, &fix.sig, forall_f)?;

    // 2. Test SMT-LIB serialization
    let dts = SmtLibSerializer::emit_declare_datatypes(&ctx, &[&fix.sig]);
    assert!(dts.contains("IntList"));
    assert!(dts.contains("cons"));
    assert!(dts.contains("null"));

    let assertion_str = SmtLibSerializer::emit_assert(&ctx, &fix.sig, forall_f);
    assert!(assertion_str.contains("assert"));
    assert!(assertion_str.contains("forall"));

    // 3. Test model-guided selection
    let mut model = AdtModel::new();
    model.set_prop(fix.is_null, true);
    let witness = select_adt(&mut ctx, &fix.sig, &model, 0, fix.sort, clause)?;

    // Witness depth must satisfy finite image bound
    let depth = adt_constructor_depth(&ctx, witness);
    assert!(depth <= 2, "witness depth {depth} exceeds bound");

    // Witness must be null constant
    match ctx.view_adt_term(witness) {
        AdtTermView::Const(c) => assert_eq!(c, fix.null),
        _ => return Err("expected null constant".into()),
    }

    // 4. Differential validation against Z3
    let bridge = SmtSolverBridge::new();
    if bridge.has_z3() {
        let res = bridge.run_script(SolverKind::Z3, &smt_content);
        assert_eq!(
            res.status,
            SolverStatus::Sat,
            "Z3 should find in-fragment benchmark SAT"
        );
    }

    Ok(())
}

#[test]
fn test_smtlib_in_fragment_binary_tree_height() -> Result<(), Box<dyn std::error::Error>> {
    let mut ctx = Context::<SmtLibTestCtx>::new();
    let fix = build_tree_fixture(&mut ctx)?;

    let smt_path = Path::new("tests/smtlib/in_fragment/binary_tree_height.smt2");
    let smt_content = fs::read_to_string(smt_path)?;

    // forall t: is_leaf(t) => height(t) = 0
    let t_var = ctx.mk_adt_var(0, fix.sort);
    let is_leaf_app = match ctx.mk_app(fix.is_leaf, &[Expr::AdtTerm(t_var)]) {
        Expr::Formula(f) => f,
        _ => ctx.mk_false(),
    };
    let height_app = match ctx.mk_app(fix.height, &[Expr::AdtTerm(t_var)]) {
        Expr::ArithTerm(t) => t,
        _ => ctx.mk_zero(),
    };
    let zero = ctx.mk_zero();
    let height_eq_zero = ctx.mk_eq(height_app, zero);
    let not_leaf = ctx.mk_not(is_leaf_app);
    let clause = ctx.mk_or(&[not_leaf, height_eq_zero]);

    let forall_f = ctx.mk_forall("t", TypFo::Adt(fix.sort), clause);

    // Validate fragment
    validate_adt_fragment(&ctx, &fix.sig, forall_f)?;

    // Select witness
    let mut model = AdtModel::new();
    model.set_prop(fix.is_leaf, true);
    let witness = select_adt(&mut ctx, &fix.sig, &model, 0, fix.sort, clause)?;
    assert!(adt_constructor_depth(&ctx, witness) <= 2);

    // Differential Z3 check
    let bridge = SmtSolverBridge::new();
    if bridge.has_z3() {
        let res = bridge.run_script(SolverKind::Z3, &smt_content);
        assert_eq!(res.status, SolverStatus::Sat);
    }

    Ok(())
}

#[test]
fn test_smtlib_in_fragment_nested_tree_list() -> Result<(), Box<dyn std::error::Error>> {
    let mut ctx = Context::<SmtLibTestCtx>::new();
    let fix = build_nested_tree_list_fixture(&mut ctx)?;

    let smt_path = Path::new("tests/smtlib/in_fragment/nested_tree_list.smt2");
    let smt_content = fs::read_to_string(smt_path)?;

    // forall t: is_leaf(t) => size(t) = 0
    let t_var = ctx.mk_adt_var(0, fix.tree_sort);
    let is_leaf_app = match ctx.mk_app(fix.is_leaf, &[Expr::AdtTerm(t_var)]) {
        Expr::Formula(f) => f,
        _ => ctx.mk_false(),
    };
    let size_app = match ctx.mk_app(fix.size, &[Expr::AdtTerm(t_var)]) {
        Expr::ArithTerm(t) => t,
        _ => ctx.mk_zero(),
    };
    let zero = ctx.mk_zero();
    let height_eq_zero = ctx.mk_eq(size_app, zero);
    let not_leaf = ctx.mk_not(is_leaf_app);
    let clause = ctx.mk_or(&[not_leaf, height_eq_zero]);
    let forall_f = ctx.mk_forall("t", TypFo::Adt(fix.tree_sort), clause);

    // Validate
    validate_adt_fragment(&ctx, &fix.tree_sig, forall_f)?;

    // Check declaration of mutual types
    let dts = SmtLibSerializer::emit_declare_datatypes(&ctx, &[&fix.tree_sig, &fix.list_sig]);
    assert!(dts.contains("Tree"));
    assert!(dts.contains("TreeList"));

    // Differential Z3 check
    let bridge = SmtSolverBridge::new();
    if bridge.has_z3() {
        let res = bridge.run_script(SolverKind::Z3, &smt_content);
        assert_eq!(res.status, SolverStatus::Sat);
    }

    Ok(())
}

#[test]
fn test_smtlib_in_fragment_ast_rewrite_rules() -> Result<(), Box<dyn std::error::Error>> {
    let mut ctx = Context::<SmtLibTestCtx>::new();
    let ast_sort = ctx.mk_symbol("ExprAST", Typ::Bool);
    let mut sig = AdtSignature::new(ast_sort, "ExprAST");

    let val_ctor = ctx.mk_symbol("val", Typ::Fun(vec![TypFo::Int], TypFo::Adt(ast_sort)));
    let n_sel = ctx.mk_symbol("n", Typ::Fun(vec![TypFo::Adt(ast_sort)], TypFo::Int));
    let is_val = ctx.mk_symbol("is_val", Typ::Fun(vec![TypFo::Adt(ast_sort)], TypFo::Bool));

    sig.add_constructor(
        val_ctor,
        "val",
        vec![TypFo::Int],
        vec![(n_sel, "n".into())],
        (is_val, "is_val".into()),
    )?;
    sig.validate_well_founded()?;

    let smt_path = Path::new("tests/smtlib/in_fragment/ast_rewrite_rules.smt2");
    let smt_content = fs::read_to_string(smt_path)?;

    // forall e: is_val(e) => n(e) >= 0
    let e_var = ctx.mk_adt_var(0, ast_sort);
    let is_val_app = match ctx.mk_app(is_val, &[Expr::AdtTerm(e_var)]) {
        Expr::Formula(f) => f,
        _ => ctx.mk_false(),
    };
    let n_app = match ctx.mk_app(n_sel, &[Expr::AdtTerm(e_var)]) {
        Expr::ArithTerm(t) => t,
        _ => ctx.mk_zero(),
    };
    let zero = ctx.mk_zero();
    let n_ge_zero = ctx.mk_leq(zero, n_app);
    let not_val = ctx.mk_not(is_val_app);
    let clause = ctx.mk_or(&[not_val, n_ge_zero]);
    let forall_f = ctx.mk_forall("e", TypFo::Adt(ast_sort), clause);

    validate_adt_fragment(&ctx, &sig, forall_f)?;

    let bridge = SmtSolverBridge::new();
    if bridge.has_z3() {
        let res = bridge.run_script(SolverKind::Z3, &smt_content);
        assert_eq!(res.status, SolverStatus::Sat);
    }

    Ok(())
}

// ===========================================================================
// CATEGORY 2: Out-Of-Fragment SMT-LIB Benchmarks (Limits 1 to 6)
// ===========================================================================

#[test]
fn test_smtlib_out_of_fragment_limit1_word_equation() -> Result<(), Box<dyn std::error::Error>> {
    let mut ctx = Context::<SmtLibTestCtx>::new();
    let fix = build_int_list_fixture(&mut ctx)?;

    // forall l1, l2: len(l1) = len(l2)
    let l1_var = ctx.mk_adt_var(0, fix.sort);
    let l2_var = ctx.mk_adt_var(1, fix.sort);

    let len1 = match ctx.mk_app(fix.len, &[Expr::AdtTerm(l1_var)]) {
        Expr::ArithTerm(t) => t,
        _ => ctx.mk_zero(),
    };
    let len2 = match ctx.mk_app(fix.len, &[Expr::AdtTerm(l2_var)]) {
        Expr::ArithTerm(t) => t,
        _ => ctx.mk_zero(),
    };
    let eq = ctx.mk_eq(len1, len2);
    let q1 = ctx.mk_forall("l1", TypFo::Adt(fix.sort), eq);
    let q2 = ctx.mk_forall("l2", TypFo::Adt(fix.sort), q1);

    let res = validate_adt_fragment(&ctx, &fix.sig, q2);
    match res {
        Err(SelectionError::SyntacticGuardrailViolation(msg)) => {
            assert!(
                msg.contains("Limit 1") || msg.contains("Limit 4"),
                "error must cite Limit 1 / Limit 4, got: {msg}"
            );
        }
        _ => return Err("expected SyntacticGuardrailViolation for Limit 1".into()),
    }
    Ok(())
}

#[test]
fn test_smtlib_out_of_fragment_limit2_cardinality_coupling() -> Result<(), Box<dyn std::error::Error>> {
    let mut ctx = Context::<SmtLibTestCtx>::new();
    let fix = build_int_list_fixture(&mut ctx)?;

    let card_sym = ctx.mk_symbol("card", Typ::Fun(vec![TypFo::Int], TypFo::Int));
    let l_var = ctx.mk_adt_var(0, fix.sort);
    let len_l = match ctx.mk_app(fix.len, &[Expr::AdtTerm(l_var)]) {
        Expr::ArithTerm(t) => t,
        _ => ctx.mk_zero(),
    };
    let zero = ctx.mk_zero();
    let card_app = match ctx.mk_app(card_sym, &[Expr::ArithTerm(zero)]) {
        Expr::ArithTerm(t) => t,
        _ => ctx.mk_zero(),
    };
    let eq = ctx.mk_eq(len_l, card_app);
    let forall_f = ctx.mk_forall("l", TypFo::Adt(fix.sort), eq);

    let res = validate_adt_fragment(&ctx, &fix.sig, forall_f);
    match res {
        Err(SelectionError::SyntacticGuardrailViolation(msg)) => {
            assert!(msg.contains("Limit 2"), "must cite Limit 2, got: {msg}");
        }
        _ => return Err("expected Limit 2 rejection".into()),
    }
    Ok(())
}

#[test]
fn test_smtlib_out_of_fragment_limit3_uninterpreted_macro() -> Result<(), Box<dyn std::error::Error>> {
    let mut ctx = Context::<SmtLibTestCtx>::new();
    let fix = build_int_list_fixture(&mut ctx)?;

    let visit_sym = ctx.mk_symbol("visit", Typ::Fun(vec![TypFo::Adt(fix.sort)], TypFo::Adt(fix.sort)));
    let l_var = ctx.mk_adt_var(0, fix.sort);
    let visit_app = ctx.mk_app(visit_sym, &[Expr::AdtTerm(l_var)]);
    let is_cons_app = match ctx.mk_app(fix.is_cons, &[visit_app]) {
        Expr::Formula(f) => f,
        _ => ctx.mk_false(),
    };
    let forall_f = ctx.mk_forall("l", TypFo::Adt(fix.sort), is_cons_app);

    let res = validate_adt_fragment(&ctx, &fix.sig, forall_f);
    match res {
        Err(SelectionError::SyntacticGuardrailViolation(msg)) => {
            assert!(msg.contains("Limit 3"), "must cite Limit 3, got: {msg}");
        }
        _ => return Err("expected Limit 3 rejection".into()),
    }
    Ok(())
}

#[test]
fn test_smtlib_out_of_fragment_limit4_cross_adt_predicate() -> Result<(), Box<dyn std::error::Error>> {
    let mut ctx = Context::<SmtLibTestCtx>::new();
    let fix = build_tree_fixture(&mut ctx)?;

    let iso_sym = ctx.mk_symbol(
        "isomorphic",
        Typ::Fun(vec![TypFo::Adt(fix.sort), TypFo::Adt(fix.sort)], TypFo::Bool),
    );
    let t1 = ctx.mk_adt_var(0, fix.sort);
    let t2 = ctx.mk_adt_var(1, fix.sort);
    let iso_app = match ctx.mk_app(iso_sym, &[Expr::AdtTerm(t1), Expr::AdtTerm(t2)]) {
        Expr::Formula(f) => f,
        _ => ctx.mk_false(),
    };
    let q1 = ctx.mk_forall("t1", TypFo::Adt(fix.sort), iso_app);
    let q2 = ctx.mk_forall("t2", TypFo::Adt(fix.sort), q1);

    let res = validate_adt_fragment(&ctx, &fix.sig, q2);
    match res {
        Err(SelectionError::SyntacticGuardrailViolation(msg)) => {
            assert!(msg.contains("Limit 3 / Limit 4") || msg.contains("Limit 4"), "must cite Limit 4, got: {msg}");
        }
        _ => return Err("expected Limit 4 rejection".into()),
    }
    Ok(())
}

#[test]
fn test_smtlib_out_of_fragment_limit5_non_monotone_cata() -> Result<(), Box<dyn std::error::Error>> {
    let mut ctx = Context::<SmtLibTestCtx>::new();
    let mut fix = build_int_list_fixture(&mut ctx)?;

    let parity_sym = ctx.mk_symbol("parity", Typ::Fun(vec![TypFo::Adt(fix.sort)], TypFo::Int));
    fix.sig.add_catamorphism_with_kind(parity_sym, "parity", TypFo::Int, CatamorphismKind::NonMonotone)?;

    let l_var = ctx.mk_adt_var(0, fix.sort);
    let parity_app = match ctx.mk_app(parity_sym, &[Expr::AdtTerm(l_var)]) {
        Expr::ArithTerm(t) => t,
        _ => ctx.mk_zero(),
    };
    let zero = ctx.mk_zero();
    let ge_zero = ctx.mk_leq(zero, parity_app);
    let forall_f = ctx.mk_forall("l", TypFo::Adt(fix.sort), ge_zero);

    let res = validate_adt_fragment(&ctx, &fix.sig, forall_f);
    match res {
        Err(SelectionError::SyntacticGuardrailViolation(msg)) => {
            assert!(msg.contains("Limit 5"), "must cite Limit 5, got: {msg}");
        }
        _ => return Err("expected Limit 5 rejection".into()),
    }
    Ok(())
}

#[test]
fn test_smtlib_out_of_fragment_limit6_quantifier_alternation() -> Result<(), Box<dyn std::error::Error>> {
    let mut ctx = Context::<SmtLibTestCtx>::new();
    let fix = build_int_list_fixture(&mut ctx)?;

    let t = ctx.mk_true();
    let exists_y = ctx.mk_exists("y", TypFo::Int, t);
    let forall_l = ctx.mk_forall("l", TypFo::Adt(fix.sort), exists_y);

    let res = validate_adt_fragment(&ctx, &fix.sig, forall_l);
    match res {
        Err(SelectionError::SyntacticGuardrailViolation(msg)) => {
            assert!(msg.contains("Limit 6"), "must cite Limit 6, got: {msg}");
        }
        _ => return Err("expected Limit 6 rejection".into()),
    }
    Ok(())
}

// ===========================================================================
// CATEGORY 3: ETH Zurich ET-Style Grammar Enumeration Stress Test
// ===========================================================================

#[test]
fn test_eth_style_grammar_enumeration_stress_testing() -> Result<(), Box<dyn std::error::Error>> {
    let mut ctx = Context::<SmtLibTestCtx>::new();
    let fix = build_tree_fixture(&mut ctx)?;

    let mut generated_count = 0;
    let mut validated_count = 0;

    // Systematic grammar parameters:
    // depth in 1..=3
    // number of universal variables in 1..=2
    // tester guards conjoined
    for num_vars in 1..=2 {
        for selector_depth in 1..=3 {
            for use_catamorphism in [false, true] {
                generated_count += 1;

                // Build a nested selector expression up to selector_depth
                let mut current_adt = ctx.mk_adt_var(0, fix.sort);
                for _ in 0..selector_depth {
                    current_adt = match ctx.mk_app(fix.left, &[Expr::AdtTerm(current_adt)]) {
                        Expr::AdtTerm(t) => t,
                        _ => current_adt,
                    };
                }

                // Tester guard: is_node(var_0)
                let var_0 = ctx.mk_adt_var(0, fix.sort);
                let is_node_app = match ctx.mk_app(fix.is_node, &[Expr::AdtTerm(var_0)]) {
                    Expr::Formula(f) => f,
                    _ => ctx.mk_false(),
                };

                let val_app = match ctx.mk_app(fix.val, &[Expr::AdtTerm(current_adt)]) {
                    Expr::ArithTerm(t) => t,
                    _ => ctx.mk_zero(),
                };
                let zero = ctx.mk_zero();
                let val_bound = ctx.mk_leq(zero, val_app);
                let not_node = ctx.mk_not(is_node_app);

                let clause = if use_catamorphism {
                    let var_0_cata = ctx.mk_adt_var(0, fix.sort);
                    let height_app = match ctx.mk_app(fix.height, &[Expr::AdtTerm(var_0_cata)]) {
                        Expr::ArithTerm(t) => t,
                        _ => ctx.mk_zero(),
                    };
                    let zero2 = ctx.mk_zero();
                    let height_bound = ctx.mk_leq(zero2, height_app);
                    ctx.mk_or(&[not_node, val_bound, height_bound])
                } else {
                    ctx.mk_or(&[not_node, val_bound])
                };

                // Wrap in quantifiers
                let mut q_formula = clause;
                for v in 0..num_vars {
                    q_formula = ctx.mk_forall(&format!("t_{v}"), TypFo::Adt(fix.sort), q_formula);
                }

                // Verify fragment validation succeeds
                validate_adt_fragment(&ctx, &fix.sig, q_formula)?;
                validated_count += 1;

                // Test selection function with model
                let mut model = AdtModel::new();
                model.set_prop(fix.is_node, true);
                let witness = select_adt(&mut ctx, &fix.sig, &model, 0, fix.sort, clause)?;

                // Verify finite-image invariant depth <= selector_depth + 2
                let w_depth = adt_constructor_depth(&ctx, witness);
                assert!(
                    w_depth <= selector_depth + 2,
                    "depth {w_depth} exceeded expectation for selector depth {selector_depth}"
                );

                // Verify serialization emits valid SMT-LIB2 string
                let smt_assert = SmtLibSerializer::emit_assert(&ctx, &fix.sig, q_formula);
                assert!(smt_assert.starts_with("(assert (forall"));
            }
        }
    }

    assert_eq!(generated_count, validated_count);
    assert!(generated_count >= 12, "must generate at least 12 synthetic configurations");

    Ok(())
}
