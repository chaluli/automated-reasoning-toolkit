//! Model-Guided ADT Selection Function (`select_ADT`).
//!
//! Grounded in:
//! - Farzan & Kincaid (IJCAI 2016), §4.1: Model-guided term selection with finite image.
//! - Murphy & Kincaid: Fine-grained strategy improvement satisfiability games.
//! - Bradley, Manna, & Sipma (CAV 2006): Read sets $\mathcal{R}$, boundary sets $\mathcal{B}$,
//!   and syntactic guardrails for decidable fragments.
//! - Chikanian (NYU Dissertation 2011, Advisor Clark Barrett): Initial term algebra $\mathcal{T}(\Omega)$,
//!   congruence closure, acyclicity, and lazy splitting.
//! - Suter, Dotta, & Kuncak (2010): Prefix-suffix slicing and base-capping of unread recursive branches.

use std::collections::{HashMap, HashSet};
use std::fmt;

use crate::syntax::{
    AdtTerm, AdtTermView, ArithCmp, ArithTerm, ArithTermView, ArrTermView, Atom, Context, Expr,
    Formula, FormulaView, Proposition, Quantifier, Symbol, TypFo,
};

use super::signature::{AdtSignature, CatamorphismKind};

/// Diagnostics and error states for ADT model-guided selection.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum SelectionError {
    /// Variable not found or ill-sorted.
    VariableNotFound(u32),
    /// Model assigns contradictory testers to the same term (violating constructor disjointness).
    TesterClash {
        var: u32,
        constructors: Vec<Symbol>,
    },
    /// Occurs-check failed: cyclic term construction detected ($x \approx C(\dots, x, \dots)$).
    OccursCheckCycle { var: u32 },
    /// Formula violates the syntactic guardrails of the ADT property fragment.
    SyntacticGuardrailViolation(String),
    /// ADT signature lacks a base constructor (violates well-foundedness).
    NotWellFounded(Symbol),
    /// Internal resolution or typing error.
    InternalError(String),
}

impl fmt::Display for SelectionError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::VariableNotFound(v) => write!(f, "target variable #{v} not found in formula"),
            Self::TesterClash { var, constructors } => write!(
                f,
                "tester clash on #{var}: model satisfies conflicting constructors {constructors:?}"
            ),
            Self::OccursCheckCycle { var } => {
                write!(f, "occurs-check cycle detected involving #{var}")
            }
            Self::SyntacticGuardrailViolation(msg) => {
                write!(f, "syntactic guardrail violation: {msg}")
            }
            Self::NotWellFounded(s) => {
                write!(f, "ADT sort {s:?} is not well-founded (lacks base constructor)")
            }
            Self::InternalError(msg) => write!(f, "internal selection error: {msg}"),
        }
    }
}

impl std::error::Error for SelectionError {}

/// A prefix trie capturing selector paths applied to a target variable in formula $F$.
///
/// For example, if $F$ contains $car(x)$ and $car(cdr(x))$, the trie contains:
/// - root
///   - $car$ -> leaf
///   - $cdr$ -> $car$ -> leaf
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct ReadSetTrie {
    /// Sub-tries indexed by selector symbol.
    pub children: HashMap<Symbol, ReadSetTrie>,
}

impl ReadSetTrie {
    /// Create a new empty trie.
    pub fn new() -> Self {
        Self {
            children: HashMap::new(),
        }
    }

    /// Insert a selector path into the trie.
    /// The path is ordered from outermost selector to innermost (or vice versa).
    /// Here `path[0]` is the selector applied directly to the root variable.
    pub fn insert_path(&mut self, path: &[Symbol]) {
        if let Some((&first, rest)) = path.split_first() {
            let child = self.children.entry(first).or_default();
            child.insert_path(rest);
        }
    }

    /// Maximum selector depth represented in the trie.
    pub fn max_depth(&self) -> usize {
        let mut depth = 0;
        for child in self.children.values() {
            depth = depth.max(1 + child.max_depth());
        }
        depth
    }

    /// Check if a selector is observed at the current root.
    pub fn has_selector(&self, sel: Symbol) -> bool {
        self.children.contains_key(&sel)
    }

    /// Retrieve the sub-trie for a selector.
    pub fn get_child(&self, sel: Symbol) -> Option<&ReadSetTrie> {
        self.children.get(&sel)
    }
}

/// Boundary set $\mathcal{B}_{ADT}$ extracted from testers and base cases.
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct BoundarySet {
    /// Testers asserted on the target variable.
    pub active_testers: HashSet<Symbol>,
}

/// A candidate model valuation for ADT and background theory symbols.
#[derive(Debug, Clone, Default)]
pub struct AdtModel<C> {
    /// Truth valuations of atomic propositions or tester applications.
    pub prop_eval: HashMap<Symbol, bool>,
    /// Model-assigned terms for selector chains or expressions.
    pub expr_eval: HashMap<Expr<C>, Expr<C>>,
    /// Direct variable equality assignments: var_index -> assigned term.
    pub var_eval: HashMap<u32, Expr<C>>,
}

impl<C> AdtModel<C> {
    /// Create a new empty model.
    pub fn new() -> Self {
        Self {
            prop_eval: HashMap::new(),
            expr_eval: HashMap::new(),
            var_eval: HashMap::new(),
        }
    }

    /// Assign a truth value to a proposition or tester symbol.
    pub fn set_prop(&mut self, sym: Symbol, val: bool) {
        self.prop_eval.insert(sym, val);
    }

    /// Assign an evaluated witness expression to a term.
    pub fn set_term(&mut self, term: Expr<C>, val: Expr<C>) {
        self.expr_eval.insert(term, val);
    }

    /// Assign an equivalent term to a variable index.
    pub fn set_var(&mut self, var: u32, term: Expr<C>) {
        self.var_eval.insert(var, term);
    }

    /// Query the truth value of a tester/proposition.
    pub fn eval_prop(&self, sym: Symbol) -> Option<bool> {
        self.prop_eval.get(&sym).copied()
    }

    /// Query the evaluated witness for a term.
    pub fn eval_term(&self, term: &Expr<C>) -> Option<Expr<C>> {
        self.expr_eval.get(term).copied()
    }

    /// Query direct variable equality.
    pub fn eval_var(&self, var: u32) -> Option<Expr<C>> {
        self.var_eval.get(&var).copied()
    }
}

/// Syntactic guardrail validator for the ADT Property Fragment.
///
/// Enforces Theorem 4 of Bradley et al. (CAV 2006) and the research axioms:
/// Universally quantified ADT variables must NEVER appear nested inside generative constructors
/// in value constraints (e.g. $\forall x.\, \varphi(Add(x, Val(5)))$ is rejected).
pub fn validate_adt_fragment<C>(
    ctx: &Context<C>,
    sig: &AdtSignature,
    formula: Formula<C>,
) -> Result<(), SelectionError> {
    let mut bound_vars = HashSet::new();
    validate_formula_rec(ctx, sig, formula, &mut bound_vars, false)
}

fn validate_formula_rec<C>(
    ctx: &Context<C>,
    sig: &AdtSignature,
    formula: Formula<C>,
    bound_vars: &mut HashSet<u32>,
    in_forall: bool,
) -> Result<(), SelectionError> {
    match ctx.view_formula(formula) {
        FormulaView::True | FormulaView::False => Ok(()),
        FormulaView::And(cs) | FormulaView::Or(cs) => {
            for c in cs {
                validate_formula_rec(ctx, sig, c, bound_vars, in_forall)?;
            }
            Ok(())
        }
        FormulaView::Not(c) => validate_formula_rec(ctx, sig, c, bound_vars, in_forall),
        FormulaView::Quantify(Quantifier::Forall, _, TypFo::Adt(_), body) => {
            // Shift bound vars: new bound var is index 0
            let mut next_bound = HashSet::new();
            for &v in bound_vars.iter() {
                next_bound.insert(v + 1);
            }
            next_bound.insert(0);
            validate_formula_rec(ctx, sig, body, &mut next_bound, true)
        }
        FormulaView::Quantify(Quantifier::Forall, _, _, body) => {
            let mut next_bound = HashSet::new();
            for &v in bound_vars.iter() {
                next_bound.insert(v + 1);
            }
            validate_formula_rec(ctx, sig, body, &mut next_bound, true)
        }
        FormulaView::Quantify(Quantifier::Exists, _, _, body) => {
            // Limit 6: Reject quantifier alternation beyond ∃*∀*
            if in_forall {
                return Err(SelectionError::SyntacticGuardrailViolation(
                    "quantifier alternation beyond ∃*∀* is outside the decidable fragment (Limit 6)".into(),
                ));
            }
            let mut next_bound = HashSet::new();
            for &v in bound_vars.iter() {
                next_bound.insert(v + 1);
            }
            validate_formula_rec(ctx, sig, body, &mut next_bound, false)
        }
        FormulaView::Ite(c, t, e) => {
            validate_formula_rec(ctx, sig, c, bound_vars, in_forall)?;
            validate_formula_rec(ctx, sig, t, bound_vars, in_forall)?;
            validate_formula_rec(ctx, sig, e, bound_vars, in_forall)
        }
        FormulaView::Atom(Atom::Arith(cmp, a, b)) => {
            if cmp == ArithCmp::Eq {
                let mut vars_a = HashSet::new();
                let mut uninterpreted_a = false;
                collect_catamorphic_universal_vars(
                    ctx,
                    sig,
                    a,
                    bound_vars,
                    &mut vars_a,
                    &mut uninterpreted_a,
                );

                let mut vars_b = HashSet::new();
                let mut uninterpreted_b = false;
                collect_catamorphic_universal_vars(
                    ctx,
                    sig,
                    b,
                    bound_vars,
                    &mut vars_b,
                    &mut uninterpreted_b,
                );

                // Limit 1 & 4: Relational catamorphic equality across distinct universal variables
                for &va in &vars_a {
                    for &vb in &vars_b {
                        if va != vb {
                            return Err(SelectionError::SyntacticGuardrailViolation(format!(
                                "relational equality between catamorphisms of distinct universal variables (#{va} and #{vb}) is outside the decidable fragment (Limit 1 / Limit 4)"
                            )));
                        }
                    }
                }

                // Limit 2: Relational coupling between ADT catamorphism and foreign theory measure
                if (!vars_a.is_empty() && uninterpreted_b) || (!vars_b.is_empty() && uninterpreted_a) {
                    return Err(SelectionError::SyntacticGuardrailViolation(
                        "relational coupling between ADT catamorphism and foreign theory measure is outside the decidable fragment (Limit 2)".into(),
                    ));
                }
            }

            check_expr_guardrails(ctx, sig, Expr::ArithTerm(a), bound_vars)?;
            check_expr_guardrails(ctx, sig, Expr::ArithTerm(b), bound_vars)
        }
        FormulaView::Atom(Atom::ArrEq(a, b)) => {
            check_expr_guardrails(ctx, sig, Expr::ArrTerm(a), bound_vars)?;
            check_expr_guardrails(ctx, sig, Expr::ArrTerm(b), bound_vars)
        }
        FormulaView::Proposition(Proposition::App(sym, args)) => {
            // Limit 3 & 4: Uninterpreted predicate seeing universal ADT variables directly
            if !sig.is_tester(sym) && !sig.is_selector(sym) {
                for arg in &args {
                    if expr_contains_bound_adt_var(ctx, *arg, bound_vars) {
                        return Err(SelectionError::SyntacticGuardrailViolation(format!(
                            "universal variable nested under uninterpreted predicate {:?}; only registered testers and selectors are admissible (Limit 3 / Limit 4)",
                            ctx.show_symbol(sym)
                        )));
                    }
                }
            }
            for arg in args {
                check_expr_guardrails(ctx, sig, arg, bound_vars)?;
            }
            Ok(())
        }
        FormulaView::Proposition(Proposition::Var(_)) => Ok(()),
    }
}

/// Helper checking if an expression contains an ADT term referencing one of the bound variables.
fn expr_contains_bound_adt_var<C>(
    ctx: &Context<C>,
    expr: Expr<C>,
    bound_vars: &HashSet<u32>,
) -> bool {
    match expr {
        Expr::AdtTerm(t) => match ctx.view_adt_term(t) {
            AdtTermView::Var(idx, _) => bound_vars.contains(&idx),
            AdtTermView::Constructor { args, .. } | AdtTermView::App(_, args) => {
                args.iter().any(|arg| expr_contains_bound_adt_var(ctx, *arg, bound_vars))
            }
            AdtTermView::Ite(_, t, e) => {
                expr_contains_bound_adt_var(ctx, Expr::AdtTerm(t), bound_vars)
                    || expr_contains_bound_adt_var(ctx, Expr::AdtTerm(e), bound_vars)
            }
            AdtTermView::Const(_) => false,
        },
        Expr::ArithTerm(t) => match ctx.view_arith_term(t) {
            ArithTermView::App(_, args) => {
                args.iter().any(|arg| expr_contains_bound_adt_var(ctx, *arg, bound_vars))
            }
            ArithTermView::Add(cs) | ArithTermView::Mul(cs) => {
                cs.iter().any(|c| expr_contains_bound_adt_var(ctx, Expr::ArithTerm(*c), bound_vars))
            }
            ArithTermView::Div(a, b) | ArithTermView::Mod(a, b) => {
                expr_contains_bound_adt_var(ctx, Expr::ArithTerm(a), bound_vars)
                    || expr_contains_bound_adt_var(ctx, Expr::ArithTerm(b), bound_vars)
            }
            ArithTermView::Floor(a) | ArithTermView::Neg(a) => {
                expr_contains_bound_adt_var(ctx, Expr::ArithTerm(a), bound_vars)
            }
            ArithTermView::Ite(_, t, e) => {
                expr_contains_bound_adt_var(ctx, Expr::ArithTerm(t), bound_vars)
                    || expr_contains_bound_adt_var(ctx, Expr::ArithTerm(e), bound_vars)
            }
            _ => false,
        },
        Expr::ArrTerm(t) => match ctx.view_arr_term(t) {
            ArrTermView::App(_, args) => {
                args.iter().any(|arg| expr_contains_bound_adt_var(ctx, *arg, bound_vars))
            }
            ArrTermView::Store(arr, idx, val) => {
                expr_contains_bound_adt_var(ctx, Expr::ArrTerm(arr), bound_vars)
                    || expr_contains_bound_adt_var(ctx, Expr::ArithTerm(idx), bound_vars)
                    || expr_contains_bound_adt_var(ctx, Expr::ArithTerm(val), bound_vars)
            }
            ArrTermView::Ite(_, t, e) => {
                expr_contains_bound_adt_var(ctx, Expr::ArrTerm(t), bound_vars)
                    || expr_contains_bound_adt_var(ctx, Expr::ArrTerm(e), bound_vars)
            }
            ArrTermView::Var(_) => false,
        },
        Expr::Formula(_) => false,
    }
}

/// Collects any universally bound ADT variables appearing under catamorphisms within an arithmetic term,
/// and flags if uninterpreted non-ADT function symbols appear.
fn collect_catamorphic_universal_vars<C>(
    ctx: &Context<C>,
    sig: &AdtSignature,
    term: ArithTerm<C>,
    bound_vars: &HashSet<u32>,
    out_vars: &mut HashSet<u32>,
    out_has_foreign_uninterpreted: &mut bool,
) {
    match ctx.view_arith_term(term) {
        ArithTermView::App(sym, args) => {
            if sig.is_catamorphism(sym) {
                if let Some(Expr::AdtTerm(adt)) = args.first() {
                    if let AdtTermView::Var(idx, _) = ctx.view_adt_term(*adt) {
                        if bound_vars.contains(&idx) {
                            out_vars.insert(idx);
                        }
                    }
                }
            } else if !sig.is_selector(sym) {
                // An uninterpreted arithmetic function/measure (e.g. card(S))
                *out_has_foreign_uninterpreted = true;
            }
            for arg in args {
                if let Expr::ArithTerm(sub) = arg {
                    collect_catamorphic_universal_vars(
                        ctx,
                        sig,
                        sub,
                        bound_vars,
                        out_vars,
                        out_has_foreign_uninterpreted,
                    );
                }
            }
        }
        ArithTermView::Add(cs) | ArithTermView::Mul(cs) => {
            for c in cs {
                collect_catamorphic_universal_vars(
                    ctx,
                    sig,
                    c,
                    bound_vars,
                    out_vars,
                    out_has_foreign_uninterpreted,
                );
            }
        }
        ArithTermView::Div(x, y) | ArithTermView::Mod(x, y) => {
            collect_catamorphic_universal_vars(
                ctx,
                sig,
                x,
                bound_vars,
                out_vars,
                out_has_foreign_uninterpreted,
            );
            collect_catamorphic_universal_vars(
                ctx,
                sig,
                y,
                bound_vars,
                out_vars,
                out_has_foreign_uninterpreted,
            );
        }
        ArithTermView::Floor(x) | ArithTermView::Neg(x) => {
            collect_catamorphic_universal_vars(
                ctx,
                sig,
                x,
                bound_vars,
                out_vars,
                out_has_foreign_uninterpreted,
            );
        }
        ArithTermView::Ite(_, t, e) => {
            collect_catamorphic_universal_vars(
                ctx,
                sig,
                t,
                bound_vars,
                out_vars,
                out_has_foreign_uninterpreted,
            );
            collect_catamorphic_universal_vars(
                ctx,
                sig,
                e,
                bound_vars,
                out_vars,
                out_has_foreign_uninterpreted,
            );
        }
        _ => {}
    }
}

fn check_expr_guardrails<C>(
    ctx: &Context<C>,
    sig: &AdtSignature,
    expr: Expr<C>,
    bound_vars: &HashSet<u32>,
) -> Result<(), SelectionError> {
    if bound_vars.is_empty() {
        return Ok(());
    }

    match expr {
        Expr::AdtTerm(t) => match ctx.view_adt_term(t) {
            AdtTermView::Constructor { constructor, args } => {
                if sig.is_selector(constructor) {
                    // Selector: permitted read
                } else if let Some(decl) = sig.get_catamorphism(constructor) {
                    // Limit 5: Reject non-monotone catamorphism
                    if decl.kind == CatamorphismKind::NonMonotone {
                        return Err(SelectionError::SyntacticGuardrailViolation(format!(
                            "non-monotone catamorphism {:?} breaks politeness and smoothness assumptions (Limit 5)",
                            decl.name
                        )));
                    }
                } else if sig.get_constructor(constructor).is_some() {
                    // Generative constructors: check that no bound variable is passed directly as an argument
                    for arg in &args {
                        if let Expr::AdtTerm(arg_t) = arg {
                            if let AdtTermView::Var(idx, _) = ctx.view_adt_term(*arg_t) {
                                if bound_vars.contains(&idx) {
                                    return Err(SelectionError::SyntacticGuardrailViolation(format!(
                                        "universally quantified variable #{idx} nested inside generative constructor {:?}",
                                        sig.get_constructor(constructor).map(|c| c.name.as_str()).unwrap_or("unknown")
                                    )));
                                }
                            }
                        }
                    }
                } else if !sig.is_tester(constructor) {
                    // Limit 3: Uninterpreted function returning ADT
                    for arg in &args {
                        if expr_contains_bound_adt_var(ctx, *arg, bound_vars) {
                            return Err(SelectionError::SyntacticGuardrailViolation(format!(
                                "universal variable nested under uninterpreted function {:?}; only registered selectors and pure catamorphisms are admissible (Limit 3)",
                                ctx.show_symbol(constructor)
                            )));
                        }
                    }
                }
                // Recurse into all arguments
                for arg in args {
                    check_expr_guardrails(ctx, sig, arg, bound_vars)?;
                }
                Ok(())
            }
            AdtTermView::App(sym, args) => {
                if !sig.is_selector(sym)
                    && !sig.is_catamorphism(sym)
                    && sig.get_constructor(sym).is_none()
                    && !sig.is_tester(sym)
                {
                    // Limit 3: Uninterpreted function returning ADT
                    for arg in &args {
                        if expr_contains_bound_adt_var(ctx, *arg, bound_vars) {
                            return Err(SelectionError::SyntacticGuardrailViolation(format!(
                                "universal variable nested under uninterpreted function {:?}; only registered selectors and pure catamorphisms are admissible (Limit 3)",
                                ctx.show_symbol(sym)
                            )));
                        }
                    }
                }
                for arg in args {
                    check_expr_guardrails(ctx, sig, arg, bound_vars)?;
                }
                Ok(())
            }
            AdtTermView::Ite(c, t, e) => {
                validate_formula_rec(ctx, sig, c, &mut bound_vars.clone(), true)?;
                check_expr_guardrails(ctx, sig, Expr::AdtTerm(t), bound_vars)?;
                check_expr_guardrails(ctx, sig, Expr::AdtTerm(e), bound_vars)
            }
            AdtTermView::Const(_) | AdtTermView::Var(..) => Ok(()),
        },
        Expr::ArithTerm(t) => match ctx.view_arith_term(t) {
            ArithTermView::Add(cs) | ArithTermView::Mul(cs) => {
                for c in cs {
                    check_expr_guardrails(ctx, sig, Expr::ArithTerm(c), bound_vars)?;
                }
                Ok(())
            }
            ArithTermView::Div(a, b) | ArithTermView::Mod(a, b) => {
                check_expr_guardrails(ctx, sig, Expr::ArithTerm(a), bound_vars)?;
                check_expr_guardrails(ctx, sig, Expr::ArithTerm(b), bound_vars)
            }
            ArithTermView::Floor(a) | ArithTermView::Neg(a) => {
                check_expr_guardrails(ctx, sig, Expr::ArithTerm(a), bound_vars)
            }
            ArithTermView::App(sym, args) => {
                if let Some(decl) = sig.get_catamorphism(sym) {
                    // Limit 5: Reject non-monotone catamorphism
                    if decl.kind == CatamorphismKind::NonMonotone {
                        return Err(SelectionError::SyntacticGuardrailViolation(format!(
                            "non-monotone catamorphism {:?} breaks politeness and smoothness assumptions (Limit 5)",
                            decl.name
                        )));
                    }
                } else if !sig.is_selector(sym) {
                    // Limit 3: Uninterpreted function returning Arith
                    for arg in &args {
                        if expr_contains_bound_adt_var(ctx, *arg, bound_vars) {
                            return Err(SelectionError::SyntacticGuardrailViolation(format!(
                                "universal variable nested under uninterpreted function {:?}; only registered selectors and pure catamorphisms are admissible (Limit 3)",
                                ctx.show_symbol(sym)
                            )));
                        }
                    }
                }
                for arg in args {
                    check_expr_guardrails(ctx, sig, arg, bound_vars)?;
                }
                Ok(())
            }
            ArithTermView::Ite(c, t, e) => {
                validate_formula_rec(ctx, sig, c, &mut bound_vars.clone(), true)?;
                check_expr_guardrails(ctx, sig, Expr::ArithTerm(t), bound_vars)?;
                check_expr_guardrails(ctx, sig, Expr::ArithTerm(e), bound_vars)
            }
            ArithTermView::Select(arr, idx) => {
                check_expr_guardrails(ctx, sig, Expr::ArrTerm(arr), bound_vars)?;
                check_expr_guardrails(ctx, sig, Expr::ArithTerm(idx), bound_vars)
            }
            ArithTermView::Real(_) | ArithTermView::Var(..) => Ok(()),
        },
        Expr::ArrTerm(t) => match ctx.view_arr_term(t) {
            ArrTermView::Store(arr, idx, val) => {
                check_expr_guardrails(ctx, sig, Expr::ArrTerm(arr), bound_vars)?;
                check_expr_guardrails(ctx, sig, Expr::ArithTerm(idx), bound_vars)?;
                check_expr_guardrails(ctx, sig, Expr::ArithTerm(val), bound_vars)
            }
            ArrTermView::App(sym, args) => {
                if !sig.is_selector(sym) && !sig.is_catamorphism(sym) {
                    for arg in &args {
                        if expr_contains_bound_adt_var(ctx, *arg, bound_vars) {
                            return Err(SelectionError::SyntacticGuardrailViolation(format!(
                                "universal variable nested under uninterpreted function {:?}; only registered selectors and pure catamorphisms are admissible (Limit 3)",
                                ctx.show_symbol(sym)
                            )));
                        }
                    }
                }
                for arg in args {
                    check_expr_guardrails(ctx, sig, arg, bound_vars)?;
                }
                Ok(())
            }
            ArrTermView::Ite(c, t, e) => {
                validate_formula_rec(ctx, sig, c, &mut bound_vars.clone(), true)?;
                check_expr_guardrails(ctx, sig, Expr::ArrTerm(t), bound_vars)?;
                check_expr_guardrails(ctx, sig, Expr::ArrTerm(e), bound_vars)
            }
            ArrTermView::Var(_) => Ok(()),
        },
        Expr::Formula(f) => validate_formula_rec(ctx, sig, f, &mut bound_vars.clone(), true),
    }
}

/// Collect the ADT Read Set $\mathcal{R}_{ADT}$, Boundary Set $\mathcal{B}_{ADT}$,
/// and explicit equations $EQ_{ADT}$ for the target variable in formula $F$.
fn collect_projections<C>(
    ctx: &Context<C>,
    sig: &AdtSignature,
    target_var: u32,
    formula: Formula<C>,
    read_trie: &mut ReadSetTrie,
    boundary: &mut BoundarySet,
    eq_set: &mut Vec<Expr<C>>,
) {
    collect_projections_rec(ctx, sig, target_var, formula, read_trie, boundary, eq_set);
}

fn collect_projections_rec<C>(
    ctx: &Context<C>,
    sig: &AdtSignature,
    target_var: u32,
    formula: Formula<C>,
    read_trie: &mut ReadSetTrie,
    boundary: &mut BoundarySet,
    eq_set: &mut Vec<Expr<C>>,
) {
    match ctx.view_formula(formula) {
        FormulaView::True | FormulaView::False => {}
        FormulaView::And(cs) | FormulaView::Or(cs) => {
            for c in cs {
                collect_projections_rec(ctx, sig, target_var, c, read_trie, boundary, eq_set);
            }
        }
        FormulaView::Not(c) => {
            collect_projections_rec(ctx, sig, target_var, c, read_trie, boundary, eq_set);
        }
        FormulaView::Ite(c, t, e) => {
            collect_projections_rec(ctx, sig, target_var, c, read_trie, boundary, eq_set);
            collect_projections_rec(ctx, sig, target_var, t, read_trie, boundary, eq_set);
            collect_projections_rec(ctx, sig, target_var, e, read_trie, boundary, eq_set);
        }
        FormulaView::Quantify(_, _, _, body) => {
            // If traversing under a quantifier, the target variable de Bruijn index would shift.
            // For quantifier-free core formulas F (as in strategy improvement), target_var is free.
            collect_projections_rec(ctx, sig, target_var + 1, body, read_trie, boundary, eq_set);
        }
        FormulaView::Atom(Atom::Arith(ArithCmp::Eq, a, b)) => {
            // Check for direct equality x = s
            let ea = Expr::ArithTerm(a);
            let eb = Expr::ArithTerm(b);
            inspect_equality(ctx, target_var, ea, eb, eq_set);
            extract_reads_from_arith(ctx, sig, target_var, a, read_trie);
            extract_reads_from_arith(ctx, sig, target_var, b, read_trie);
        }
        FormulaView::Atom(Atom::Arith(_, a, b)) => {
            extract_reads_from_arith(ctx, sig, target_var, a, read_trie);
            extract_reads_from_arith(ctx, sig, target_var, b, read_trie);
        }
        FormulaView::Atom(Atom::ArrEq(a, b)) => {
            let ea = Expr::ArrTerm(a);
            let eb = Expr::ArrTerm(b);
            inspect_equality(ctx, target_var, ea, eb, eq_set);
        }
        FormulaView::Proposition(Proposition::App(sym, args)) => {
            // Check if this is a tester predicate is_C(x)
            if sig.is_tester(sym) {
                if let Some(Expr::AdtTerm(t)) = args.first() {
                    if let AdtTermView::Var(idx, _) = ctx.view_adt_term(*t) {
                        if idx == target_var {
                            boundary.active_testers.insert(sym);
                        }
                    }
                }
            }
            // Check for reads in arguments
            for arg in args {
                extract_reads_from_expr(ctx, sig, target_var, arg, read_trie);
            }
        }
        FormulaView::Proposition(Proposition::Var(_)) => {}
    }
}

fn inspect_equality<C>(
    ctx: &Context<C>,
    target_var: u32,
    a: Expr<C>,
    b: Expr<C>,
    eq_set: &mut Vec<Expr<C>>,
) {
    if is_target_var(ctx, target_var, a) && !expr_contains_var(ctx, target_var, b) {
        eq_set.push(b);
    } else if is_target_var(ctx, target_var, b) && !expr_contains_var(ctx, target_var, a) {
        eq_set.push(a);
    }
}

fn is_target_var<C>(ctx: &Context<C>, target_var: u32, expr: Expr<C>) -> bool {
    match expr {
        Expr::AdtTerm(t) => matches!(ctx.view_adt_term(t), AdtTermView::Var(idx, _) if idx == target_var),
        Expr::ArithTerm(t) => matches!(ctx.view_arith_term(t), ArithTermView::Var(idx, _) if idx == target_var),
        Expr::ArrTerm(t) => matches!(ctx.view_arr_term(t), ArrTermView::Var(idx) if idx == target_var),
        Expr::Formula(_) => false,
    }
}

fn expr_contains_var<C>(ctx: &Context<C>, target_var: u32, expr: Expr<C>) -> bool {
    ctx.free_vars(&expr).contains_key(&target_var)
}

fn extract_reads_from_expr<C>(
    ctx: &Context<C>,
    sig: &AdtSignature,
    target_var: u32,
    expr: Expr<C>,
    read_trie: &mut ReadSetTrie,
) {
    match expr {
        Expr::AdtTerm(t) => extract_reads_from_adt(ctx, sig, target_var, t, read_trie),
        Expr::ArithTerm(t) => extract_reads_from_arith(ctx, sig, target_var, t, read_trie),
        Expr::ArrTerm(t) => {
            if let ArrTermView::App(_, args) = ctx.view_arr_term(t) {
                for arg in args {
                    extract_reads_from_expr(ctx, sig, target_var, arg, read_trie);
                }
            }
        }
        Expr::Formula(_) => {}
    }
}

fn extract_reads_from_adt<C>(
    ctx: &Context<C>,
    sig: &AdtSignature,
    target_var: u32,
    term: AdtTerm<C>,
    read_trie: &mut ReadSetTrie,
) {
    // Check if this term is a selector chain ending at target_var
    let mut chain = Vec::new();
    let mut curr = Expr::AdtTerm(term);

    while let Expr::AdtTerm(adt_curr) = curr {
        match ctx.view_adt_term(adt_curr) {
            AdtTermView::Constructor { constructor, args } => {
                if sig.is_selector(constructor) {
                    if let Some(first_arg) = args.first() {
                        chain.push(constructor);
                        curr = *first_arg;
                    } else {
                        break;
                    }
                } else {
                    for arg in args {
                        extract_reads_from_expr(ctx, sig, target_var, arg, read_trie);
                    }
                    return;
                }
            }
            AdtTermView::Var(idx, _) => {
                if idx == target_var && !chain.is_empty() {
                    // chain was collected from outer to inner; reverse so [0] is root selector
                    chain.reverse();
                    read_trie.insert_path(&chain);
                }
                return;
            }
            AdtTermView::App(_, args) => {
                for arg in args {
                    extract_reads_from_expr(ctx, sig, target_var, arg, read_trie);
                }
                return;
            }
            _ => return,
        }
    }
}

fn extract_reads_from_arith<C>(
    ctx: &Context<C>,
    sig: &AdtSignature,
    target_var: u32,
    term: ArithTerm<C>,
    read_trie: &mut ReadSetTrie,
) {
    match ctx.view_arith_term(term) {
        ArithTermView::App(sym, args) => {
            // Check if this symbol is a selector projecting from ADT to arithmetic (e.g. car(x) where elem is Int)
            if sig.is_selector(sym) {
                if let Some(first) = args.first() {
                    let mut chain = vec![sym];
                    let mut curr = *first;
                    while let Expr::AdtTerm(adt_curr) = curr {
                        match ctx.view_adt_term(adt_curr) {
                            AdtTermView::Constructor { constructor, args: c_args } => {
                                if sig.is_selector(constructor) {
                                    if let Some(first_arg) = c_args.first() {
                                        chain.push(constructor);
                                        curr = *first_arg;
                                    } else {
                                        break;
                                    }
                                } else {
                                    break;
                                }
                            }
                            AdtTermView::Var(idx, _) => {
                                if idx == target_var {
                                    chain.reverse();
                                    read_trie.insert_path(&chain);
                                }
                                return;
                            }
                            _ => break,
                        }
                    }
                }
            }
            for arg in args {
                extract_reads_from_expr(ctx, sig, target_var, arg, read_trie);
            }
        }
        ArithTermView::Add(cs) | ArithTermView::Mul(cs) => {
            for c in cs {
                extract_reads_from_arith(ctx, sig, target_var, c, read_trie);
            }
        }
        ArithTermView::Div(a, b) | ArithTermView::Mod(a, b) => {
            extract_reads_from_arith(ctx, sig, target_var, a, read_trie);
            extract_reads_from_arith(ctx, sig, target_var, b, read_trie);
        }
        ArithTermView::Floor(a) | ArithTermView::Neg(a) => {
            extract_reads_from_arith(ctx, sig, target_var, a, read_trie);
        }
        ArithTermView::Real(_) | ArithTermView::Var(..) | ArithTermView::Ite(..) | ArithTermView::Select(..) => {}
    }
}

/// The Model-Guided ADT Selection Function $select_{ADT}(M, x, F)$.
///
/// Computes a witness term $t$ such that:
/// 1. $x \notin fv(t)$ ($fv(t) \subseteq fv(F) \setminus \{x\}$).
/// 2. $M \models F[x \mapsto t]$ (Model Preservation).
/// 3. $\{select_{ADT}(M, x, F) : M \models F\}$ is provably finite (Finite Image).
/// 4. $t$ is well-founded and acyclic within $\mathcal{T}(\Omega)$.
pub fn select_adt<C>(
    ctx: &mut Context<C>,
    sig: &AdtSignature,
    model: &AdtModel<C>,
    target_var: u32,
    sort: Symbol,
    formula: Formula<C>,
) -> Result<AdtTerm<C>, SelectionError> {
    sig.validate_well_founded()
        .map_err(|_| SelectionError::NotWellFounded(sig.sort))?;

    // Step 1: Collect syntactic projections (Read Set, Boundary Set, Direct Equalities)
    let mut read_trie = ReadSetTrie::new();
    let mut boundary = BoundarySet::default();
    let mut eq_set = Vec::new();

    collect_projections(
        ctx,
        sig,
        target_var,
        formula,
        &mut read_trie,
        &mut boundary,
        &mut eq_set,
    );

    // Step 2: Direct Equality check (EQ_ADT) — Farzan & Kincaid Case 1
    if let Some(Expr::AdtTerm(adt_t)) = eq_set.first() {
        if !expr_contains_var(ctx, target_var, Expr::AdtTerm(*adt_t)) {
            return Ok(*adt_t);
        }
    }

    // Also check direct model equality
    if let Some(Expr::AdtTerm(adt_t)) = model.eval_var(target_var) {
        if !expr_contains_var(ctx, target_var, Expr::AdtTerm(adt_t)) {
            return Ok(adt_t);
        }
    }

    // Step 3: Determine Active Constructor via Testers and Model
    let mut satisfied_constructors = Vec::new();
    for &tester_sym in &boundary.active_testers {
        if model.eval_prop(tester_sym) == Some(true) {
            if let Some(ctor) = sig.constructor_of_tester(tester_sym) {
                satisfied_constructors.push(ctor);
            }
        }
    }

    // Adversarial check: Tester Clash
    if satisfied_constructors.len() > 1 {
        return Err(SelectionError::TesterClash {
            var: target_var,
            constructors: satisfied_constructors,
        });
    }

    let active_ctor_sym = if let Some(&ctor) = satisfied_constructors.first() {
        ctor
    } else {
        // If no tester was satisfied, check if selectors actively read fields of a specific constructor
        let mut selector_inferred = None;
        for &sel_sym in read_trie.children.keys() {
            if let Some((ctor, _)) = sig.constructor_of_selector(sel_sym) {
                selector_inferred = Some(ctor);
                break;
            }
        }
        if let Some(ctor) = selector_inferred {
            ctor
        } else {
            // Default to canonical well-founded base constructor (e.g. null, leaf)
            sig.base_constructor()
                .map(|c| c.symbol)
                .ok_or(SelectionError::NotWellFounded(sig.sort))?
        }
    };

    // Step 4: Prefix Unrolling with Base Capping
    let witness = synthesize_witness_rec(
        ctx,
        sig,
        model,
        target_var,
        sort,
        active_ctor_sym,
        &read_trie,
    )?;

    // Step 5: Occurs check / Cycle detection
    if expr_contains_var(ctx, target_var, Expr::AdtTerm(witness)) {
        return Err(SelectionError::OccursCheckCycle { var: target_var });
    }

    // Invariant Assertions:
    // 1. Finite-Image Bound: Depth must be bounded by the maximum selector read depth + 1.
    let max_read_depth = read_trie.max_depth();
    let depth = adt_constructor_depth(ctx, witness);
    debug_assert!(
        depth <= max_read_depth + 1,
        "Invariant violation: witness constructor depth {} exceeds finite-image bound {}",
        depth,
        max_read_depth + 1
    );

    // 2. Acyclicity: Synthesized witness must never contain free target variable.
    debug_assert!(
        !expr_contains_var(ctx, target_var, Expr::AdtTerm(witness)),
        "Invariant violation: synthesized witness contains free target variable #{target_var}"
    );

    Ok(witness)
}

fn synthesize_witness_rec<C>(
    ctx: &mut Context<C>,
    sig: &AdtSignature,
    model: &AdtModel<C>,
    target_var: u32,
    _sort: Symbol,
    ctor_sym: Symbol,
    read_trie: &ReadSetTrie,
) -> Result<AdtTerm<C>, SelectionError> {
    let ctor_decl = sig
        .get_constructor(ctor_sym)
        .cloned()
        .ok_or(SelectionError::InternalError("constructor declaration not found".into()))?;

    // Base constructor (nullary or non-recursive base case)
    if ctor_decl.is_base && ctor_decl.arg_types.is_empty() {
        return Ok(ctx.mk_adt_app(ctor_sym, &[]));
    }

    let mut args: Vec<Expr<C>> = Vec::with_capacity(ctor_decl.arg_types.len());

    for (&arg_typ, &sel_sym) in ctor_decl.arg_types.iter().zip(ctor_decl.selectors.iter()) {
        let child_trie = read_trie.get_child(sel_sym);

        match arg_typ {
            TypFo::Adt(child_sort) => {
                if let Some(sub_trie) = child_trie {
                    // Selector is in read set: determine child constructor
                    let child_ctor = determine_child_constructor(sig, model, sub_trie)?;
                    let child_witness = synthesize_witness_rec(
                        ctx,
                        sig,
                        model,
                        target_var,
                        child_sort,
                        child_ctor,
                        sub_trie,
                    )?;
                    args.push(Expr::AdtTerm(child_witness));
                } else {
                    // BASE CAPPING: Unread recursive branch is capped with canonical base constructor!
                    let base_ctor = sig
                        .base_constructor()
                        .ok_or(SelectionError::NotWellFounded(sig.sort))?;
                    let empty_trie = ReadSetTrie::new();
                    let base_term = synthesize_witness_rec(
                        ctx,
                        sig,
                        model,
                        target_var,
                        child_sort,
                        base_ctor.symbol,
                        &empty_trie,
                    )?;
                    args.push(Expr::AdtTerm(base_term));
                }
            }
            TypFo::Int => {
                // Scalar integer argument: evaluate in model or default to 0
                let val_expr = if let Some(_sub_trie) = child_trie {
                    // Create selector application handle to lookup in model
                    let var_adt = ctx.mk_adt_var(target_var, sig.sort);
                    let sel_app = ctx.mk_app(sel_sym, &[Expr::AdtTerm(var_adt)]);
                    if let Some(evaluated) = model.eval_term(&sel_app) {
                        evaluated
                    } else {
                        Expr::ArithTerm(ctx.mk_zero())
                    }
                } else {
                    Expr::ArithTerm(ctx.mk_zero())
                };
                args.push(val_expr);
            }
            TypFo::Real => {
                args.push(Expr::ArithTerm(ctx.mk_zero()));
            }
            TypFo::Bool => {
                args.push(Expr::Formula(ctx.mk_false()));
            }
            TypFo::Arr => {
                return Err(SelectionError::InternalError(
                    "arrays inside inductive ADT fields not yet supported in selection".into(),
                ));
            }
        }
    }

    Ok(ctx.mk_adt_app(ctor_sym, &args))
}

fn determine_child_constructor<C>(
    sig: &AdtSignature,
    _model: &AdtModel<C>,
    sub_trie: &ReadSetTrie,
) -> Result<Symbol, SelectionError> {
    // Check if sub-trie specifies selectors belonging to a constructor
    for &sel_sym in sub_trie.children.keys() {
        if let Some((ctor, _)) = sig.constructor_of_selector(sel_sym) {
            return Ok(ctor);
        }
    }
    // Fallback to canonical base constructor
    sig.base_constructor()
        .map(|c| c.symbol)
        .ok_or(SelectionError::NotWellFounded(sig.sort))
}

/// Compute the constructor depth of an ADT term in the term algebra $\mathcal{T}(\Omega)$.
pub fn adt_constructor_depth<C>(ctx: &Context<C>, term: AdtTerm<C>) -> usize {
    match ctx.view_adt_term(term) {
        AdtTermView::Constructor { args, .. } | AdtTermView::App(_, args) => {
            let mut max_child = 0;
            for arg in &args {
                if let Expr::AdtTerm(child) = arg {
                    max_child = max_child.max(adt_constructor_depth(ctx, *child));
                }
            }
            1 + max_child
        }
        AdtTermView::Const(_) | AdtTermView::Var(..) => 1,
        AdtTermView::Ite(_, t, e) => {
            1 + adt_constructor_depth(ctx, t).max(adt_constructor_depth(ctx, e))
        }
    }
}
