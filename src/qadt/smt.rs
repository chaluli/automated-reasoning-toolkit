//! SMT-LIB 2.7 Integration, Serialization, and Differential Solver Bridge.
//!
//! Grounded in:
//! - SMT-LIB Standard Version 2.7 (2025): Datatypes theory `(declare-datatypes ...)`,
//!   indexed testers `((_ is C) x)`, and universal quantification.
//! - Barrett, Tinelli, et al.: Politeness and Nelson-Oppen theory combination.
//! - Reynolds et al.: Automated Reasoning with Nested and Mutually Recursive Datatypes.

use std::fmt::Write as FmtWrite;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::time::Instant;

use crate::syntax::{
    AdtTerm, AdtTermView, ArithCmp, ArithTerm, ArithTermView, ArrTermView, Atom, Context, Expr,
    Formula, FormulaView, Proposition, Quantifier, TypFo,
};

use super::signature::AdtSignature;

/// SMT-LIB2 Serializer for QADT Signatures and Formulas.
#[derive(Debug, Clone, Default)]
pub struct SmtLibSerializer;

impl SmtLibSerializer {
    /// Emit SMT-LIB 2.7 `(declare-datatypes ...)` for a collection of signatures (supporting mutual recursion).
    pub fn emit_declare_datatypes<C>(ctx: &Context<C>, sigs: &[&AdtSignature]) -> String {
        if sigs.is_empty() {
            return String::new();
        }

        let mut out = String::new();
        let _ = write!(out, "(declare-datatypes (");
        for sig in sigs {
            let sort_name = ctx.show_symbol(sig.sort);
            let _ = write!(out, "({sort_name} 0) ");
        }
        let _ = write!(out, ")\n  (\n");

        for sig in sigs {
            let _ = write!(out, "    (");
            for ctor in sig.constructors() {
                if ctor.arg_types.is_empty() {
                    let _ = write!(out, "({} ) ", ctor.name);
                } else {
                    let _ = write!(out, "({}", ctor.name);
                    for (sel_sym, arg_typ) in ctor.selectors.iter().zip(ctor.arg_types.iter()) {
                        let sel_name = sig
                            .get_selector(*sel_sym)
                            .map(|s| s.name.as_str())
                            .unwrap_or("sel");
                        let typ_str = match *arg_typ {
                            TypFo::Int => "Int",
                            TypFo::Real => "Real",
                            TypFo::Bool => "Bool",
                            TypFo::Arr => "Array",
                            TypFo::Adt(s) => ctx.show_symbol(s),
                        };
                        let _ = write!(out, " ({sel_name} {typ_str})");
                    }
                    let _ = write!(out, ") ");
                }
            }
            out.push_str(")\n");
        }
        out.push_str("  )\n)\n");
        out
    }

    /// Emit an SMT-LIB2 `(assert ...)` statement for a formula.
    pub fn emit_assert<C>(ctx: &Context<C>, sig: &AdtSignature, formula: Formula<C>) -> String {
        let mut out = String::new();
        let mut bound_names = Vec::new();
        let _ = write!(out, "(assert ");
        Self::emit_formula_rec(ctx, sig, formula, &mut bound_names, &mut out);
        out.push_str(")\n");
        out
    }

    fn emit_formula_rec<C>(
        ctx: &Context<C>,
        sig: &AdtSignature,
        formula: Formula<C>,
        bound_names: &mut Vec<String>,
        out: &mut String,
    ) {
        match ctx.view_formula(formula) {
            FormulaView::True => out.push_str("true"),
            FormulaView::False => out.push_str("false"),
            FormulaView::Not(c) => {
                out.push_str("(not ");
                Self::emit_formula_rec(ctx, sig, c, bound_names, out);
                out.push(')');
            }
            FormulaView::And(cs) => {
                out.push_str("(and");
                for c in cs {
                    out.push(' ');
                    Self::emit_formula_rec(ctx, sig, c, bound_names, out);
                }
                out.push(')');
            }
            FormulaView::Or(cs) => {
                out.push_str("(or");
                for c in cs {
                    out.push(' ');
                    Self::emit_formula_rec(ctx, sig, c, bound_names, out);
                }
                out.push(')');
            }
            FormulaView::Ite(c, t, e) => {
                out.push_str("(ite ");
                Self::emit_formula_rec(ctx, sig, c, bound_names, out);
                out.push(' ');
                Self::emit_formula_rec(ctx, sig, t, bound_names, out);
                out.push(' ');
                Self::emit_formula_rec(ctx, sig, e, bound_names, out);
                out.push(')');
            }
            FormulaView::Quantify(q, name, typ, body) => {
                let q_str = match q {
                    Quantifier::Forall => "forall",
                    Quantifier::Exists => "exists",
                };
                let typ_str = match typ {
                    TypFo::Int => "Int",
                    TypFo::Real => "Real",
                    TypFo::Bool => "Bool",
                    TypFo::Arr => "Array",
                    TypFo::Adt(s) => ctx.show_symbol(s),
                };
                let var_name = format!("{}_{}", name, bound_names.len());
                let _ = write!(out, "({q_str} (({var_name} {typ_str})) ");
                bound_names.push(var_name);
                Self::emit_formula_rec(ctx, sig, body, bound_names, out);
                bound_names.pop();
                out.push(')');
            }
            FormulaView::Atom(Atom::Arith(cmp, a, b)) => {
                let op = match cmp {
                    ArithCmp::Eq => "=",
                    ArithCmp::Leq => "<=",
                    ArithCmp::Lt => "<",
                };
                let _ = write!(out, "({op} ");
                Self::emit_arith_rec(ctx, sig, a, bound_names, out);
                out.push(' ');
                Self::emit_arith_rec(ctx, sig, b, bound_names, out);
                out.push(')');
            }
            FormulaView::Atom(Atom::ArrEq(a, b)) => {
                let _ = write!(out, "(= ");
                Self::emit_expr_rec(ctx, sig, Expr::ArrTerm(a), bound_names, out);
                out.push(' ');
                Self::emit_expr_rec(ctx, sig, Expr::ArrTerm(b), bound_names, out);
                out.push(')');
            }
            FormulaView::Proposition(Proposition::App(sym, args)) => {
                if sig.is_tester(sym) {
                    if let Some(ctor) = sig.constructor_of_tester(sym) {
                        let ctor_name = sig.get_constructor(ctor).map(|c| c.name.as_str()).unwrap_or("ctor");
                        let _ = write!(out, "((_ is {ctor_name}) ");
                        if let Some(arg) = args.first() {
                            Self::emit_expr_rec(ctx, sig, *arg, bound_names, out);
                        }
                        out.push(')');
                        return;
                    }
                }
                let sym_name = ctx.show_symbol(sym);
                if args.is_empty() {
                    out.push_str(sym_name);
                } else {
                    let _ = write!(out, "({sym_name}");
                    for arg in args {
                        out.push(' ');
                        Self::emit_expr_rec(ctx, sig, arg, bound_names, out);
                    }
                    out.push(')');
                }
            }
            FormulaView::Proposition(Proposition::Var(idx)) => {
                let _ = write!(out, "p_{idx}");
            }
        }
    }

    fn emit_arith_rec<C>(
        ctx: &Context<C>,
        sig: &AdtSignature,
        term: ArithTerm<C>,
        bound_names: &[String],
        out: &mut String,
    ) {
        match ctx.view_arith_term(term) {
            ArithTermView::Real(c) => {
                let _ = write!(out, "{c}");
            }
            ArithTermView::Var(idx, _) => {
                if let Some(name) = bound_names.iter().rev().nth(idx as usize) {
                    out.push_str(name);
                } else {
                    let _ = write!(out, "var_{idx}");
                }
            }
            ArithTermView::Add(cs) => {
                out.push_str("(+");
                for c in cs {
                    out.push(' ');
                    Self::emit_arith_rec(ctx, sig, c, bound_names, out);
                }
                out.push(')');
            }
            ArithTermView::Mul(cs) => {
                out.push_str("(*");
                for c in cs {
                    out.push(' ');
                    Self::emit_arith_rec(ctx, sig, c, bound_names, out);
                }
                out.push(')');
            }
            ArithTermView::Neg(c) => {
                out.push_str("(- ");
                Self::emit_arith_rec(ctx, sig, c, bound_names, out);
                out.push(')');
            }
            ArithTermView::Div(a, b) => {
                out.push_str("(div ");
                Self::emit_arith_rec(ctx, sig, a, bound_names, out);
                out.push(' ');
                Self::emit_arith_rec(ctx, sig, b, bound_names, out);
                out.push(')');
            }
            ArithTermView::Mod(a, b) => {
                out.push_str("(mod ");
                Self::emit_arith_rec(ctx, sig, a, bound_names, out);
                out.push(' ');
                Self::emit_arith_rec(ctx, sig, b, bound_names, out);
                out.push(')');
            }
            ArithTermView::Floor(c) => {
                Self::emit_arith_rec(ctx, sig, c, bound_names, out);
            }
            ArithTermView::App(sym, args) => {
                let sym_name = ctx.show_symbol(sym);
                let _ = write!(out, "({sym_name}");
                for arg in args {
                    out.push(' ');
                    Self::emit_expr_rec(ctx, sig, arg, bound_names, out);
                }
                out.push(')');
            }
            ArithTermView::Ite(c, t, e) => {
                out.push_str("(ite ");
                Self::emit_formula_rec(ctx, sig, c, &mut bound_names.to_vec(), out);
                out.push(' ');
                Self::emit_arith_rec(ctx, sig, t, bound_names, out);
                out.push(' ');
                Self::emit_arith_rec(ctx, sig, e, bound_names, out);
                out.push(')');
            }
            ArithTermView::Select(arr, idx) => {
                out.push_str("(select ");
                Self::emit_expr_rec(ctx, sig, Expr::ArrTerm(arr), bound_names, out);
                out.push(' ');
                Self::emit_arith_rec(ctx, sig, idx, bound_names, out);
                out.push(')');
            }
        }
    }

    fn emit_adt_rec<C>(
        ctx: &Context<C>,
        sig: &AdtSignature,
        term: AdtTerm<C>,
        bound_names: &[String],
        out: &mut String,
    ) {
        match ctx.view_adt_term(term) {
            AdtTermView::Const(sym) => {
                out.push_str(ctx.show_symbol(sym));
            }
            AdtTermView::Var(idx, _) => {
                if let Some(name) = bound_names.iter().rev().nth(idx as usize) {
                    out.push_str(name);
                } else {
                    let _ = write!(out, "adt_var_{idx}");
                }
            }
            AdtTermView::Constructor { constructor, args } | AdtTermView::App(constructor, args) => {
                let ctor_name = ctx.show_symbol(constructor);
                if args.is_empty() {
                    out.push_str(ctor_name);
                } else {
                    let _ = write!(out, "({ctor_name}");
                    for arg in args {
                        out.push(' ');
                        Self::emit_expr_rec(ctx, sig, arg, bound_names, out);
                    }
                    out.push(')');
                }
            }
            AdtTermView::Ite(c, t, e) => {
                out.push_str("(ite ");
                Self::emit_formula_rec(ctx, sig, c, &mut bound_names.to_vec(), out);
                out.push(' ');
                Self::emit_adt_rec(ctx, sig, t, bound_names, out);
                out.push(' ');
                Self::emit_adt_rec(ctx, sig, e, bound_names, out);
                out.push(')');
            }
        }
    }

    fn emit_expr_rec<C>(
        ctx: &Context<C>,
        sig: &AdtSignature,
        expr: Expr<C>,
        bound_names: &[String],
        out: &mut String,
    ) {
        match expr {
            Expr::AdtTerm(t) => Self::emit_adt_rec(ctx, sig, t, bound_names, out),
            Expr::ArithTerm(t) => Self::emit_arith_rec(ctx, sig, t, bound_names, out),
            Expr::ArrTerm(t) => match ctx.view_arr_term(t) {
                ArrTermView::Var(idx) => {
                    let _ = write!(out, "arr_{idx}");
                }
                ArrTermView::Store(arr, idx, val) => {
                    out.push_str("(store ");
                    Self::emit_expr_rec(ctx, sig, Expr::ArrTerm(arr), bound_names, out);
                    out.push(' ');
                    Self::emit_arith_rec(ctx, sig, idx, bound_names, out);
                    out.push(' ');
                    Self::emit_arith_rec(ctx, sig, val, bound_names, out);
                    out.push(')');
                }
                ArrTermView::App(sym, args) => {
                    let sym_name = ctx.show_symbol(sym);
                    let _ = write!(out, "({sym_name}");
                    for arg in args {
                        out.push(' ');
                        Self::emit_expr_rec(ctx, sig, arg, bound_names, out);
                    }
                    out.push(')');
                }
                ArrTermView::Ite(c, t, e) => {
                    out.push_str("(ite ");
                    Self::emit_formula_rec(ctx, sig, c, &mut bound_names.to_vec(), out);
                    out.push(' ');
                    Self::emit_expr_rec(ctx, sig, Expr::ArrTerm(t), bound_names, out);
                    out.push(' ');
                    Self::emit_expr_rec(ctx, sig, Expr::ArrTerm(e), bound_names, out);
                    out.push(')');
                }
            },
            Expr::Formula(f) => Self::emit_formula_rec(ctx, sig, f, &mut bound_names.to_vec(), out),
        }
    }
}

/// SMT Solver kind.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SolverKind {
    /// Z3 Theorem Prover.
    Z3,
    /// CVC5 SMT Solver.
    Cvc5,
}

/// Status result from invoking an external SMT solver.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum SolverStatus {
    /// Solver concluded satisfiability.
    Sat,
    /// Solver concluded unsatisfiability.
    Unsat,
    /// Solver timed out or returned unknown.
    Unknown,
    /// Solver returned an error.
    Error(String),
    /// Solver was skipped (e.g. binary not found on host).
    Skipped(String),
}

/// Output from executing an external SMT solver.
#[derive(Debug, Clone)]
pub struct SolverResult {
    /// Satisfiability status.
    pub status: SolverStatus,
    /// Raw output captured from stdout/stderr.
    pub raw_output: String,
    /// Execution duration in milliseconds.
    pub duration_ms: u128,
}

/// Bridge to external SMT solvers (Z3 / cvc5).
#[derive(Debug, Clone)]
pub struct SmtSolverBridge {
    z3_binary: Option<PathBuf>,
    cvc5_binary: Option<PathBuf>,
}

impl Default for SmtSolverBridge {
    fn default() -> Self {
        Self::new()
    }
}

impl SmtSolverBridge {
    /// Discover solvers on the system.
    pub fn new() -> Self {
        let z3 = Self::find_binary("z3");
        let cvc5 = Self::find_binary("cvc5");
        Self {
            z3_binary: z3,
            cvc5_binary: cvc5,
        }
    }

    /// Check if Z3 is available.
    pub fn has_z3(&self) -> bool {
        self.z3_binary.is_some()
    }

    /// Check if cvc5 is available.
    pub fn has_cvc5(&self) -> bool {
        self.cvc5_binary.is_some()
    }

    fn find_binary(name: &str) -> Option<PathBuf> {
        let candidates = [
            format!("/opt/homebrew/bin/{name}"),
            format!("/usr/local/bin/{name}"),
            format!("/usr/bin/{name}"),
        ];
        for path_str in candidates {
            let path = Path::new(&path_str);
            if path.is_file() {
                return Some(path.to_path_buf());
            }
        }

        // Check PATH via which
        if let Ok(output) = Command::new("which").arg(name).output() {
            if output.status.success() {
                let path_str = String::from_utf8_lossy(&output.stdout).trim().to_string();
                if !path_str.is_empty() {
                    return Some(PathBuf::from(path_str));
                }
            }
        }
        None
    }

    /// Execute an SMT2 script string against a solver.
    pub fn run_script(&self, kind: SolverKind, script: &str) -> SolverResult {
        let bin = match kind {
            SolverKind::Z3 => self.z3_binary.as_ref(),
            SolverKind::Cvc5 => self.cvc5_binary.as_ref(),
        };

        let Some(binary_path) = bin else {
            return SolverResult {
                status: SolverStatus::Skipped(format!("{kind:?} binary not found in PATH")),
                raw_output: String::new(),
                duration_ms: 0,
            };
        };

        let start = Instant::now();
        let mut child = match Command::new(binary_path)
            .arg("-in")
            .stdin(std::process::Stdio::piped())
            .stdout(std::process::Stdio::piped())
            .stderr(std::process::Stdio::piped())
            .spawn()
        {
            Ok(c) => c,
            Err(e) => {
                return SolverResult {
                    status: SolverStatus::Error(format!("failed to spawn {kind:?}: {e}")),
                    raw_output: String::new(),
                    duration_ms: start.elapsed().as_millis(),
                };
            }
        };

        if let Some(mut stdin) = child.stdin.take() {
            use std::io::Write;
            let _ = stdin.write_all(script.as_bytes());
        }

        let output = match child.wait_with_output() {
            Ok(o) => o,
            Err(e) => {
                return SolverResult {
                    status: SolverStatus::Error(format!("error waiting for {kind:?}: {e}")),
                    raw_output: String::new(),
                    duration_ms: start.elapsed().as_millis(),
                };
            }
        };

        let duration_ms = start.elapsed().as_millis();
        let stdout = String::from_utf8_lossy(&output.stdout).to_string();
        let stderr = String::from_utf8_lossy(&output.stderr).to_string();
        let full_output = format!("{stdout}\n{stderr}");

        let status = if stdout.contains("unsat") {
            SolverStatus::Unsat
        } else if stdout.contains("sat") {
            SolverStatus::Sat
        } else if stdout.contains("unknown") || stdout.contains("timeout") {
            SolverStatus::Unknown
        } else {
            SolverStatus::Error(full_output.clone())
        };

        SolverResult {
            status,
            raw_output: full_output,
            duration_ms,
        }
    }
}
