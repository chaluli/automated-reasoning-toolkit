//! Tests of the parser and the printer: the SMT-LIB meaning of each
//! construct, errors and their positions, scoping of declarations, and
//! round trips through the printer.

use proptest::prelude::*;

use super::{parse_script, ErrorKind, ParseError, Parser, Position};
use crate::interpretation::Interpretation;
use crate::smt::printer::{print_script, Printer};
use crate::smt::{Command, SatResult, Script};
use crate::syntax::testing::{formula, model, with_fixture, Fixture, ModelR, Val};
use crate::syntax::{Context, Expr, Formula, Typ, TypFo};

fn fail(e: impl std::fmt::Display) -> TestCaseError {
    TestCaseError::fail(e.to_string())
}

/// The truth of each assertion of `src`, in the complete interpretation
/// that gives every symbol its default value (0, `false`, the array that is
/// 0 everywhere).
fn truths(src: &str) -> Result<Vec<bool>, String> {
    Context::scope(|mut ctx| {
        let script = parse_script(&mut ctx, src).map_err(|e| e.to_string())?;
        let interp = Interpretation::new_complete();
        script
            .assertions()
            .map(|f| {
                interp
                    .evaluate_formula(&ctx, &[], f)
                    .map_err(|e| format!("{e:?}"))
            })
            .collect()
    })
}

/// The constants `a` (an array) and `c` (an `Int`), then `fact` asserted.
fn holds(fact: &str) -> Result<bool, String> {
    let src = format!("(declare-const a (Array Int Int)) (declare-const c Int) (assert {fact})");
    match truths(&src)?.as_slice() {
        [b] => Ok(*b),
        other => Err(format!("{} assertions", other.len())),
    }
}

/// Facts of SMT-LIB's core, `Ints`, `Reals_Ints` and `ArraysEx` theories.
#[test]
fn operators_mean_what_smtlib_says() -> Result<(), String> {
    let facts = [
        // Integer division and remainder are Euclidean: `0 <= mod < |b|`.
        "(= (div 7 2) 3)",
        "(= (div (- 7) 2) (- 4))",
        "(= (div 7 (- 2)) (- 3))",
        "(= (div (- 7) (- 2)) 4)",
        "(= (mod 7 2) 1)",
        "(= (mod (- 7) 2) 1)",
        "(= (mod 7 (- 2)) 1)",
        "(= (mod (- 7) (- 2)) 1)",
        "(= (div 20 3 2) 3)",
        "(= (abs (- 3)) 3)",
        "(= (abs 3) 3)",
        "(= (to_int (- 1.5)) (- 2))",
        "(= (to_int 1.5) 1)",
        "(= (to_real 2) 2.0)",
        "(is_int 2.0)",
        "(not (is_int 2.5))",
        "((_ divisible 3) 9)",
        "((_ divisible 3) (- 9))",
        "(not ((_ divisible 3) 10))",
        // Arithmetic, with `-` and `/` left-associative.
        "(= (/ 1 4) 0.25)",
        "(= (/ (+ c 1) 4) 0.25)",
        "(= (/ 8 2 2) 2)",
        "(= (- 5 1 1) 3)",
        "(= (- 5) (- 0 5))",
        "(= (* 2 3 4) 24)",
        "(= (+ 1 2 3) 6)",
        "(= 100000000000000000000000 (* 100000000000 1000000000000))",
        "(= 0.5 (/ 1 2))",
        "(= 1.50 (/ 3 2))",
        // Chainable comparisons.
        "(< 1 2 3)",
        "(not (< 1 3 2))",
        "(<= 1 1 2)",
        "(not (<= 2 1 1))",
        "(> 3 2 1)",
        "(not (> 3 1 2))",
        "(>= 2 2 1)",
        "(= 2 2 2)",
        "(not (= 2 2 3))",
        "(= (< 1 2) (< 2 3) (< 3 4))",
        "(distinct 1 2 3)",
        "(not (distinct 1 2 1))",
        // Booleans: `=>` is right-associative, `xor` left-associative.
        "(=> false true false)",
        "(not (=> true true false))",
        "(=> true true true)",
        "(xor true false)",
        "(not (xor true true))",
        "(xor true true true)",
        "(not (xor false false))",
        "(and true true true)",
        "(not (and true false true))",
        "(or false false true)",
        "(not (or false false))",
        "(= true (< 1 2))",
        "(not (= true false))",
        "(= (ite (< 1 2) 3 4) 3)",
        "(ite (< 2 1) false true)",
        // Arrays.
        "(= (select (store a 1 5) 1) 5)",
        "(= (select (store a 1 5) 2) 0)",
        "(= (store (store a 1 5) 1 0) a)",
        // `let` is parallel and shadows.
        "(= c 0)",
        "(let ((c 1)) (= c 1))",
        "(let ((x 1)) (let ((x 2) (y x)) (= y 1)))",
        "(let ((x 1) (y 2)) (< x y))",
        "(! (< 1 2) :pattern ((+ 1 2)) :weight 3)",
        // Negative literals, as Z3 reads them.
        "(= (+ 2 -1) 1)",
        "(= -2.5 (- 2.5))",
        "(let ((-1 1)) (= -1 1))",
    ];
    for fact in facts {
        assert!(holds(fact)?, "{fact}");
    }
    Ok(())
}

/// A quoted reserved word is an ordinary symbol, which can be declared,
/// defined and bound, and which the printer quotes.
#[test]
fn quoted_reserved_words_are_symbols() -> Result<(), String> {
    let src = "
        (declare-const |let| Int)
        (declare-fun |forall| (Int) Int)
        (define-fun |_| ((|as| Int)) Int (+ |as| 1))
        (assert (= |let| 0))
        (assert (let ((|!| 1)) (= |!| (|_| |let|))))
        (assert (let ((|let| 2)) (= |let| 2)))
    ";
    assert_eq!(truths(src)?, vec![true; 3]);
    let src = format!(
        "{src} (assert (forall ((|exists| Int)) (= (|forall| |exists|) (|forall| |exists|))))"
    );
    Context::scope(|mut ctx| {
        let script = parse_script(&mut ctx, &src).map_err(|e| e.to_string())?;
        let printed = print_script(&ctx, &script).map_err(|e| e.to_string())?;
        assert!(printed.contains("(declare-const |let| Int)"), "{printed}");
        let again = parse_script(&mut ctx, &printed).map_err(|e| format!("{printed}: {e}"))?;
        assert_eq!(again.assertions().count(), 4);
        Ok(())
    })
}

/// `div` by zero is one unspecified function of the dividend, used only
/// where the divisor may be zero.
#[test]
fn division_by_zero_is_explicit() -> Result<(), String> {
    Context::scope(|mut ctx| {
        let mut parser = Parser::new();
        let src = "(declare-const c Int) (assert (= (div c 2) (div c (- 3)) (mod c 0)))";
        parser.script(&mut ctx, src).map_err(|e| e.to_string())?;
        assert_eq!(parser.division_by_zero(), None);
        let script = parser
            .script(&mut ctx, "(assert (= (div c 0) (div 7 c) 1))")
            .map_err(|e| e.to_string())?;
        let div0 = parser.division_by_zero().ok_or("no division by zero")?;
        assert_eq!(
            *ctx.typ_symbol(div0),
            Typ::Fun(vec![TypFo::Int], TypFo::Int)
        );
        let phi = script.assertions().next().ok_or("no assertion")?;
        assert!(ctx.symbols(phi).contains(&div0));
        let again = parser
            .term(&mut ctx, "(div 1 c)")
            .map_err(|e| e.to_string())?;
        assert!(ctx.symbols(again).contains(&div0));
        Ok(())
    })
}

#[test]
fn definitions_expand() -> Result<(), String> {
    let src = "
        (define-fun f ((x Int) (y Int)) Int (- x y))
        (define-fun k () Int 7)
        (define-fun g ((x Real)) Bool (< x 1.5))
        (assert (= (f 5 3) 2))
        (assert (= k 7))
        (assert (g 1))
        (assert (not (g 2)))
        (assert (! (< (f 1 2) 0) :named negative))
        (assert negative)
    ";
    assert_eq!(truths(src)?, vec![true; 6]);
    Ok(())
}

/// A model of the fixture (used only for its free variables, which closed
/// formulas do not have).
fn plain_model() -> ModelR {
    ModelR {
        ints: vec![0; 2],
        reals: vec![(0, 1); 2],
        props: vec![false; 2],
        arrays: vec![(0, Vec::new()); 2],
        free: vec![Val::Bool(false)],
    }
}

/// Quantifiers, with the bound terms of `let`s and the arguments of
/// definitions moved under binders without capture. Evaluated by the
/// reference evaluator, whose quantifiers range over small domains.
#[test]
fn bound_terms_are_not_captured() -> Result<(), TestCaseError> {
    let src = "
        (define-fun f ((x Int) (y Int)) Int (- x y))
        (assert (forall ((x Int)) (exists ((y Int)) (= y x))))
        (assert (forall ((x Int)) (let ((y x)) (exists ((x Int)) (not (= x y))))))
        (assert (not (forall ((x Int)) (let ((y x)) (forall ((x Int)) (= x y))))))
        (assert (forall ((x Int)) (let ((y (+ x 1))) (forall ((z Int)) (= (- y z) (+ (- x z) 1))))))
        (assert (forall ((z Int)) (= (f z z) 0)))
        (assert (forall ((z Int)) (exists ((x Int)) (= (f x z) 0))))
        (assert (not (forall ((z Int)) (= (f z 1) z))))
        (assert (exists ((x Int) (y Int)) (and (= x 1) (= y 2) (< x y))))
        (assert (forall ((x Int) (y Int)) (=> (< x y) (not (< y x)))))
        (assert (forall ((p Bool)) (or p (not p))))
        (assert (forall ((x Real)) (exists ((y Int)) (<= (- x 1) y x))))
    ";
    with_fixture(|fx| {
        let script = parse_script(&mut fx.ctx, src).map_err(fail)?;
        let m = fx.model(&plain_model());
        for (i, f) in script.assertions().enumerate() {
            prop_assert!(fx.holds(&m, f), "assertion {}", i);
        }
        Ok(())
    })
}

#[test]
fn commands_are_recorded() -> Result<(), String> {
    let src = r#"
        (set-info :status unsat)
        (set-option :produce-models true)
        (set-logic QF_UFLIA)
        (declare-fun f (Int Real) Bool)
        (check-sat-assuming ((f 1 2.5)))
        (push 2) (pop 1) (pop)
        (get-value ((+ 1 2) (f 0 0.0)))
        (get-info :name)
        (echo "a ""b""")
        (reset-assertions)
        (exit)
    "#;
    Context::scope(|mut ctx| {
        let script = parse_script(&mut ctx, src).map_err(|e| e.to_string())?;
        assert_eq!(script.status(), Some(SatResult::Unsat));
        let [set_info, set_option, set_logic, Command::Declare(f), assuming, Command::Push(2), Command::Pop(1), Command::Pop(1), get_value, query, echo, Command::ResetAssertions, Command::Exit] =
            script.commands.as_slice()
        else {
            return Err(format!("{:?}", script.commands));
        };
        assert!(matches!(set_info, Command::SetInfo(k, Some(v)) if k == ":status" && v == "unsat"));
        assert!(
            matches!(set_option, Command::SetOption(k, Some(v)) if k == ":produce-models" && v == "true")
        );
        assert!(matches!(set_logic, Command::SetLogic(l) if l == "QF_UFLIA"));
        assert_eq!(ctx.show_symbol(*f), "f");
        assert_eq!(
            *ctx.typ_symbol(*f),
            Typ::Fun(vec![TypFo::Int, TypFo::Real], TypFo::Bool)
        );
        assert!(matches!(assuming, Command::CheckSatAssuming(fs) if fs.len() == 1));
        assert!(matches!(get_value, Command::GetValue(es) if es.len() == 2));
        assert!(matches!(query, Command::Query(q) if q == "(get-info :name)"));
        assert!(matches!(echo, Command::Echo(s) if s == "a \"b\""));
        Ok(())
    })
}

/// The error of parsing `src`.
fn error(src: &str) -> Result<ParseError, String> {
    Context::scope(|mut ctx| match parse_script(&mut ctx, src) {
        Ok(_) => Err(format!("`{src}` parsed")),
        Err(e) => Ok(e),
    })
}

fn at(line: u32, column: u32) -> Position {
    Position { line, column }
}

/// Input, where its error is, and a test of the error's kind.
type ErrorCase = (&'static str, Position, fn(&ErrorKind) -> bool);

#[test]
fn errors_say_what_and_where() -> Result<(), String> {
    let cases: Vec<ErrorCase> = vec![
        (
            "(assert (+ 1 true))",
            at(1, 14),
            |k| matches!(k, ErrorKind::Sort { operator, index: 1, .. } if operator == "+"),
        ),
        ("(assert (div 1.5 2))", at(1, 14), |k| {
            matches!(k, ErrorKind::Sort { index: 0, .. })
        }),
        (
            "(assert (forall ((x Int)) x))",
            at(1, 27),
            |k| matches!(k, ErrorKind::Sort { operator, .. } if operator == "forall"),
        ),
        ("(assert (not true false))", at(1, 10), |k| {
            matches!(k, ErrorKind::Arity { found: 2, .. })
        }),
        ("(assert x)", at(1, 9), |k| {
            *k == ErrorKind::UnknownSymbol("x".into())
        }),
        ("(frobnicate)", at(1, 2), |k| {
            *k == ErrorKind::UnknownCommand("frobnicate".into())
        }),
        ("(declare-const s String)", at(1, 18), |k| {
            matches!(k, ErrorKind::Unsupported(_))
        }),
        ("(declare-datatypes () ())", at(1, 2), |k| {
            matches!(k, ErrorKind::Unsupported(_))
        }),
        ("(assert #b101)", at(1, 9), |k| {
            matches!(k, ErrorKind::Unsupported(_))
        }),
        ("(echo \"abc)", at(1, 7), |k| {
            *k == ErrorKind::UnterminatedString
        }),
        ("(declare-const |x Int)", at(1, 16), |k| {
            *k == ErrorKind::UnterminatedSymbol
        }),
        ("(assert 1.)", at(1, 9), |k| {
            matches!(k, ErrorKind::InvalidLiteral(_))
        }),
        ("(assert {)", at(1, 9), |k| {
            *k == ErrorKind::InvalidCharacter('{')
        }),
        ("(assert (< 1 2)", at(1, 16), |k| {
            matches!(k, ErrorKind::UnexpectedEnd { .. })
        }),
        (
            "(declare-const x Int)\n  (declare-const x Int)",
            at(2, 18),
            |k| *k == ErrorKind::AlreadyDeclared("x".into()),
        ),
        ("(declare-const and Int)", at(1, 16), |k| {
            *k == ErrorKind::Predefined("and".into())
        }),
        ("(declare-const |and| Int)", at(1, 16), |k| {
            *k == ErrorKind::Predefined("and".into())
        }),
        ("(declare-const let Int)", at(1, 16), |k| {
            matches!(k, ErrorKind::Unexpected { .. })
        }),
        ("(assert (forall ((exists Int)) true))", at(1, 19), |k| {
            matches!(k, ErrorKind::Unexpected { .. })
        }),
        ("(declare-const x (_ BitVec 8))", at(1, 18), |k| {
            matches!(k, ErrorKind::Unsupported(_))
        }),
        ("(assert (let ((x 1) (x 2)) true))", at(1, 22), |k| {
            *k == ErrorKind::AlreadyDeclared("x".into())
        }),
        ("(push 1) (pop 2)", at(1, 11), |k| {
            *k == ErrorKind::Pop {
                requested: 2,
                pushed: 1,
            }
        }),
        ("(assert (let ((x 1)) (x 2)))", at(1, 23), |k| {
            matches!(k, ErrorKind::Arity { .. })
        }),
        ("(assert)", at(1, 8), |k| {
            matches!(k, ErrorKind::Unexpected { .. })
        }),
    ];
    for (src, position, is_kind) in cases {
        let e = error(src)?;
        assert_eq!(e.position, position, "{src}: {e}");
        assert!(is_kind(&e.kind), "{src}: {e}");
    }
    Ok(())
}

#[test]
fn declarations_are_scoped() -> Result<(), String> {
    let unknown = [
        "(push 1) (declare-const x Int) (pop 1) (assert (= x 0))",
        "(push 3) (declare-const x Int) (pop 2) (assert (= x 0))",
        "(declare-const x Int) (reset) (assert (= x 0))",
        "(declare-const x Int) (reset-assertions) (assert (= x 0))",
        "(push 1) (define-fun x () Int 0) (pop 1) (assert (= x 0))",
    ];
    for src in unknown {
        let e = error(src)?;
        assert_eq!(e.kind, ErrorKind::UnknownSymbol("x".into()), "{src}");
    }
    let known = [
        "(push 1) (declare-const x Int) (pop 1) (declare-const x Real) (assert (= x 0.5))",
        "(declare-const x Int) (push 3) (pop 3) (assert (= x 0))",
        "(push 1) (push 1) (declare-const x Int) (pop 1) (declare-const x Int) (assert (= x 0))",
        "(set-option :global-declarations true) (push 1) (declare-const x Int) (pop 1) (assert (= x 0))",
        "(set-option :global-declarations true) (declare-const x Int) (reset-assertions) (assert (= x 0))",
    ];
    for src in known {
        Context::scope(|mut ctx| parse_script(&mut ctx, src).map(|_| ()))
            .map_err(|e| format!("{src}: {e}"))?;
    }
    Ok(())
}

/// Names given to [`Parser::declare`] are used, and survive `reset`.
#[test]
fn declared_names_are_used() -> Result<(), String> {
    Context::scope(|mut ctx| {
        let x = ctx.mk_symbol("x", Typ::Int);
        let mut parser = Parser::new();
        parser.declare("x", x).map_err(|e| e.to_string())?;
        assert!(parser.declare("x", x).is_err());
        assert!(parser.declare("and", x).is_err());
        let y = ctx.mk_symbol("let", Typ::Int);
        parser.declare("let", y).map_err(|e| e.to_string())?;
        let quoted = parser
            .term(&mut ctx, "(< |let| 0)")
            .map_err(|e| e.to_string())?;
        assert!(ctx.symbols(quoted).contains(&y));
        let script = parser
            .script(&mut ctx, "(reset) (assert (= x 1))")
            .map_err(|e| e.to_string())?;
        let phi = script.assertions().next().ok_or("no assertion")?;
        assert!(ctx.symbols(phi).contains(&x));
        let term = parser
            .term(&mut ctx, "(+ x 1)")
            .map_err(|e| e.to_string())?;
        assert!(ctx.symbols(term).contains(&x));
        assert!(parser.term(&mut ctx, "x x").is_err());
        Ok(())
    })
}

proptest! {
    /// No input makes the parser panic.
    #[test]
    fn arbitrary_text_does_not_panic(src in "\\PC*") {
        Context::scope(|mut ctx| {
            let _ = parse_script(&mut ctx, &src);
            let _ = Parser::new().term(&mut ctx, &src);
        });
    }

    /// Nor does any sequence of SMT-LIB tokens.
    #[test]
    fn arbitrary_tokens_do_not_panic(tokens in prop::collection::vec(prop::sample::select(vec![
        "(", "(", "(", ")", ")", ")", "assert", "declare-const", "declare-fun", "define-fun",
        "push", "pop", "x", "y", "Int", "Real", "Bool", "Array", "let", "forall", "exists", "!",
        ":named", ":pattern", "+", "-", "*", "/", "div", "mod", "=", "<", "and", "not", "ite",
        "select", "store", "_", "divisible", "to_int", "0", "1", "2.5", "true", "\"s\"", "|q|",
        "#x1F", "reset", "check-sat",
    ]), 0..60)) {
        let src = tokens.join(" ");
        Context::scope(|mut ctx| {
            let _ = parse_script(&mut ctx, &src);
            let _ = Parser::new().term(&mut ctx, &src);
        });
    }
}

// ---------------------------------------------------------------------------
// The printer
// ---------------------------------------------------------------------------

/// `f` printed, then parsed back over the fixture's symbols.
fn round_trip<'id>(
    fx: &mut Fixture<'id>,
    f: Formula<'id>,
) -> Result<(String, Formula<'id>), TestCaseError> {
    let mut printer = Printer::new(&fx.ctx);
    let printed = printer.term(f).map_err(fail)?;
    let names: Vec<(String, crate::syntax::Symbol<'id>)> = fx
        .all_symbols()
        .into_iter()
        .map(|s| (printer.symbol(s), s))
        .collect();
    let mut parser = Parser::new();
    for (name, s) in names {
        parser.declare(&name, s).map_err(fail)?;
    }
    match parser.term(&mut fx.ctx, &printed) {
        Ok(Expr::Formula(g)) => Ok((printed, g)),
        Ok(e) => Err(TestCaseError::fail(format!("{printed} parsed as {e:?}"))),
        Err(e) => Err(TestCaseError::fail(format!("{printed}: {e}"))),
    }
}

proptest! {
    /// Printing and parsing back preserves meaning.
    #[test]
    fn printed_terms_parse_back_to_equivalent(phi in formula(), m in model()) {
        with_fixture(|fx| {
            let open = fx.formula(&phi);
            let closed = fx.at_free_values(&m, open);
            let (printed, parsed) = round_trip(fx, closed)?;
            let reference = fx.model(&m);
            prop_assert_eq!(fx.holds(&reference, parsed), fx.holds(&reference, closed), "{}", printed);
            Ok(())
        })?;
    }

    /// Printed terms are well-sorted by SMT-LIB's rules, which unlike this
    /// crate do not let an `Int` stand for a `Real`.
    #[test]
    fn printed_terms_are_well_sorted(phi in formula(), m in model()) {
        with_fixture(|fx| {
            let open = fx.formula(&phi);
            let closed = fx.at_free_values(&m, open);
            let printed = Printer::new(&fx.ctx).term(closed).map_err(fail)?;
            let sexp = strict::read(&printed).map_err(fail)?;
            let sort = strict::sort(&sexp, &mut strict::fixture_env()).map_err(|e| fail(format!("{printed}: {e}")))?;
            prop_assert_eq!(sort, strict::Sort::Bool);
            Ok(())
        })?;
    }
}

/// `forall y. t_d(x) <= t_d(x + y)`, where `t_0(u) = u` and `t_{k+1}(u) =
/// t_k(u) + t_k(u)`: a tree exponentially larger than its DAG, whose
/// shared subterms are closed (`t_k(x)`) or open (`t_k(x + y)`).
fn doubling<'id>(fx: &mut Fixture<'id>, depth: usize) -> Result<Formula<'id>, TestCaseError> {
    let Some(&i0) = fx.ints.first() else {
        return Err(fail("no symbols"));
    };
    let Ok(Expr::ArithTerm(x)) = fx.ctx.mk_const(i0) else {
        return Err(fail("not a term"));
    };
    let Expr::ArithTerm(y) = fx.ctx.mk_var(0, TypFo::Int) else {
        return Err(fail("not a variable"));
    };
    let mut open = fx.ctx.mk_add(&[x, y]);
    let mut closed = x;
    for _ in 0..depth {
        open = fx.ctx.mk_add(&[open, open]);
        closed = fx.ctx.mk_add(&[closed, closed]);
    }
    let body = fx.ctx.mk_leq(closed, open);
    fx.ctx.mk_forall("y", TypFo::Int, body).map_err(fail)
}

/// Sharing is printed with `let`, so a term whose tree is exponentially
/// larger than its DAG prints small, parses back no larger, and means the
/// same.
#[test]
fn shared_subterms_are_printed_once() -> Result<(), TestCaseError> {
    with_fixture(|fx| {
        let depth = 64;
        let phi = doubling(fx, depth)?;
        let (printed, parsed) = round_trip(fx, phi)?;
        prop_assert!(printed.len() < 100 * depth, "{} characters", printed.len());
        prop_assert!(fx.ctx.size(parsed) <= fx.ctx.size(phi));
        // The reference evaluator walks the tree, so check meaning smaller.
        let phi = doubling(fx, 6)?;
        let (printed, parsed) = round_trip(fx, phi)?;
        for i in -2..=2 {
            let mut m = plain_model();
            m.ints = vec![i; 2];
            let m = fx.model(&m);
            prop_assert_eq!(fx.holds(&m, parsed), fx.holds(&m, phi), "{}", printed);
        }
        Ok(())
    })
}

/// Symbols with names that are not simple symbols, or that clash, get
/// distinct printable names.
#[test]
fn names_are_made_printable_and_distinct() -> Result<(), String> {
    Context::scope(|mut ctx| {
        let names = ["x", "x", "x!1", "and", "let", "a b", "a|b", "", "1x", "|"];
        let mut terms = Vec::new();
        for name in names {
            let s = ctx.mk_symbol(name, Typ::Int);
            let Ok(Expr::ArithTerm(t)) = ctx.mk_const(s) else {
                return Err("not a term".to_string());
            };
            terms.push(t);
        }
        let sum = ctx.mk_add(&terms);
        let zero = ctx.mk_zero();
        let phi = ctx.mk_lt(zero, sum);
        let printed =
            print_script(&ctx, &Script::from_assertions([phi])).map_err(|e| e.to_string())?;
        let parsed = parse_script(&mut ctx, &printed).map_err(|e| format!("{printed}: {e}"))?;
        let declared = parsed
            .commands
            .iter()
            .filter(|c| matches!(c, Command::Declare(_)))
            .count();
        assert_eq!(declared, names.len(), "{printed}");
        let psi = parsed.assertions().next().ok_or("no assertion")?;
        assert_eq!(ctx.symbols(psi).len(), names.len(), "{printed}");
        Ok(())
    })
}

/// A printed script declares each symbol before it is used, again after
/// the `pop` of its declaration, and parses back.
#[test]
fn printed_scripts_parse_back() -> Result<(), String> {
    Context::scope(|mut ctx| {
        let x = ctx.mk_symbol("x", Typ::Int);
        let Ok(Expr::ArithTerm(xt)) = ctx.mk_const(x) else {
            return Err("not a term".into());
        };
        let one = ctx.mk_one();
        let phi = ctx.mk_lt(xt, one);
        let script = Script {
            commands: vec![
                Command::SetLogic("QF_LIA".into()),
                Command::SetInfo(":status".into(), Some("sat".into())),
                Command::Push(1),
                Command::Assert(phi),
                Command::Pop(1),
                Command::Assert(phi),
                Command::CheckSatAssuming(vec![phi]),
                Command::GetValue(vec![xt.into()]),
                Command::Echo("say \"hi\"".into()),
                Command::Query("(get-info :name)".into()),
                Command::Reset,
                Command::Assert(phi),
                Command::Exit,
            ],
        };
        let printed = print_script(&ctx, &script).map_err(|e| e.to_string())?;
        let parsed = parse_script(&mut ctx, &printed).map_err(|e| format!("{printed}: {e}"))?;
        let declarations = parsed
            .commands
            .iter()
            .filter(|c| matches!(c, Command::Declare(_)))
            .count();
        assert_eq!(declarations, 3, "{printed}");
        assert_eq!(
            parsed.commands.len(),
            script.commands.len() + 3,
            "{printed}"
        );
        assert_eq!(parsed.status(), Some(SatResult::Sat));
        assert!(parsed
            .commands
            .contains(&Command::Echo("say \"hi\"".into())));
        Ok(())
    })
}

#[test]
fn open_terms_are_not_printed() {
    Context::scope(|mut ctx| {
        let Expr::Formula(p) = ctx.mk_var(0, TypFo::Bool) else {
            return;
        };
        assert!(Printer::new(&ctx).term(p).is_err());
    });
}

/// Run `f` on a thread with a small stack.
fn on_small_stack(f: impl FnOnce() -> Result<(), String> + Send + 'static) -> Result<(), String> {
    std::thread::Builder::new()
        .stack_size(256 * 1024)
        .spawn(f)
        .map_err(|e| e.to_string())?
        .join()
        .map_err(|_| "the thread panicked".to_string())?
}

/// Deeply nested input parses, and prints, on a small stack.
#[test]
fn deep_terms_fit_a_small_stack() -> Result<(), String> {
    on_small_stack(|| {
        let depth = 50_000;
        let src = format!(
            "(declare-const c Int) (assert {}(< c 1){})",
            "(not (let ((v c)) ".repeat(depth),
            "))".repeat(depth)
        );
        Context::scope(|mut ctx| {
            let script = parse_script(&mut ctx, &src).map_err(|e| e.to_string())?;
            let printed = print_script(&ctx, &script).map_err(|e| e.to_string())?;
            let again = parse_script(&mut ctx, &printed).map_err(|e| e.to_string())?;
            let (Some(a), Some(b)) = (script.assertions().next(), again.assertions().next()) else {
                return Err("no assertion".into());
            };
            assert_eq!(ctx.size(a), ctx.size(b));
            Ok(())
        })
    })
}

/// An independent check of SMT-LIB's sorting rules, strict about `Int` and
/// `Real`.
mod strict {
    #[derive(Debug, Clone, Copy, PartialEq, Eq)]
    pub(super) enum Sort {
        Int,
        Real,
        Bool,
        Arr,
    }

    #[derive(Debug)]
    pub(super) enum Sexp {
        Atom(String),
        List(Vec<Sexp>),
    }

    /// Read one s-expression (quoted symbols lose their bars).
    pub(super) fn read(src: &str) -> Result<Sexp, String> {
        let mut stack: Vec<Vec<Sexp>> = vec![Vec::new()];
        let mut chars = src.chars().peekable();
        while let Some(c) = chars.next() {
            match c {
                '(' => stack.push(Vec::new()),
                ')' => {
                    let list = stack.pop().ok_or("unbalanced")?;
                    stack.last_mut().ok_or("unbalanced")?.push(Sexp::List(list));
                }
                '|' => {
                    let name: String = chars.by_ref().take_while(|c| *c != '|').collect();
                    stack.last_mut().ok_or("unbalanced")?.push(Sexp::Atom(name));
                }
                c if c.is_whitespace() => {}
                c => {
                    let mut atom = c.to_string();
                    while let Some(&d) = chars.peek() {
                        if d == '(' || d == ')' || d.is_whitespace() {
                            break;
                        }
                        atom.push(d);
                        chars.next();
                    }
                    stack.last_mut().ok_or("unbalanced")?.push(Sexp::Atom(atom));
                }
            }
        }
        match stack.pop() {
            Some(mut top) if stack.is_empty() && top.len() == 1 => {
                top.pop().ok_or_else(|| "empty".into())
            }
            _ => Err("not one s-expression".into()),
        }
    }

    /// The sorts of the fixture's symbols.
    pub(super) fn fixture_env() -> Vec<(String, Sort)> {
        let mut env = Vec::new();
        for i in 0..2 {
            env.push((format!("i{i}"), Sort::Int));
            env.push((format!("r{i}"), Sort::Real));
            env.push((format!("p{i}"), Sort::Bool));
            env.push((format!("a{i}"), Sort::Arr));
        }
        env
    }

    fn sort_of_sort(s: &Sexp) -> Result<Sort, String> {
        match s {
            Sexp::Atom(a) if a == "Int" => Ok(Sort::Int),
            Sexp::Atom(a) if a == "Real" => Ok(Sort::Real),
            Sexp::Atom(a) if a == "Bool" => Ok(Sort::Bool),
            Sexp::List(l) if matches!(l.as_slice(), [Sexp::Atom(a), Sexp::Atom(i), Sexp::Atom(e)] if a == "Array" && i == "Int" && e == "Int") => {
                Ok(Sort::Arr)
            }
            _ => Err(format!("bad sort {s:?}")),
        }
    }

    /// The single sort of `sorts`, which must be one of `allowed`.
    fn common(op: &str, sorts: &[Sort], allowed: &[Sort]) -> Result<Sort, String> {
        match sorts.split_first() {
            Some((first, rest)) if allowed.contains(first) && rest.iter().all(|s| s == first) => {
                Ok(*first)
            }
            _ => Err(format!("`{op}` applied to {sorts:?}")),
        }
    }

    pub(super) fn sort(e: &Sexp, env: &mut Vec<(String, Sort)>) -> Result<Sort, String> {
        use Sort::{Arr, Bool, Int, Real};
        let atom = match e {
            Sexp::Atom(a) => a,
            Sexp::List(l) => return list(l, env),
        };
        if atom.chars().all(|c| c.is_ascii_digit()) {
            return Ok(Int);
        }
        if let Some((w, f)) = atom.split_once('.') {
            if !w.is_empty()
                && !f.is_empty()
                && (w.chars().chain(f.chars())).all(|c| c.is_ascii_digit())
            {
                return Ok(Real);
            }
        }
        if atom == "true" || atom == "false" {
            return Ok(Bool);
        }
        env.iter()
            .rev()
            .find(|(n, _)| n == atom)
            .map(|(_, s)| *s)
            .ok_or_else(|| format!("unbound `{atom}`"))
            .map(|s| match s {
                Int | Real | Bool | Arr => s,
            })
    }

    fn list(l: &[Sexp], env: &mut Vec<(String, Sort)>) -> Result<Sort, String> {
        use Sort::{Arr, Bool, Int, Real};
        let Some((Sexp::Atom(op), args)) = l.split_first() else {
            return Err(format!("bad application {l:?}"));
        };
        match (op.as_str(), args) {
            ("let", [Sexp::List(bindings), body]) => {
                let mut bound = Vec::new();
                for b in bindings {
                    let Sexp::List(b) = b else {
                        return Err("bad binding".into());
                    };
                    let [Sexp::Atom(n), t] = b.as_slice() else {
                        return Err("bad binding".into());
                    };
                    bound.push((n.clone(), sort(t, env)?));
                }
                let n = bound.len();
                env.extend(bound);
                let s = sort(body, env);
                env.truncate(env.len() - n);
                s
            }
            ("forall" | "exists", [Sexp::List(vars), body]) => {
                let mut n = 0;
                for v in vars {
                    let Sexp::List(v) = v else {
                        return Err("bad variable".into());
                    };
                    let [Sexp::Atom(name), s] = v.as_slice() else {
                        return Err("bad variable".into());
                    };
                    env.push((name.clone(), sort_of_sort(s)?));
                    n += 1;
                }
                let s = sort(body, env);
                env.truncate(env.len() - n);
                common(op, &[s?], &[Bool])
            }
            _ => {
                let sorts = args
                    .iter()
                    .map(|a| sort(a, env))
                    .collect::<Result<Vec<_>, _>>()?;
                let n = sorts.len();
                let arith = [Int, Real];
                match op.as_str() {
                    "not" if n == 1 => common(op, &sorts, &[Bool]),
                    "and" | "or" | "=>" | "xor" if n >= 2 => common(op, &sorts, &[Bool]),
                    "=" | "distinct" if n >= 2 => {
                        common(op, &sorts, &[Int, Real, Bool, Arr]).map(|_| Bool)
                    }
                    "ite" => match sorts.as_slice() {
                        [Bool, a, b] if a == b => Ok(*a),
                        _ => Err(format!("`ite` applied to {sorts:?}")),
                    },
                    "-" if n == 1 => common(op, &sorts, &arith),
                    "+" | "-" | "*" if n >= 2 => common(op, &sorts, &arith),
                    "/" if n >= 2 => common(op, &sorts, &[Real]),
                    "div" | "mod" if n == 2 => common(op, &sorts, &[Int]),
                    "abs" if n == 1 => common(op, &sorts, &[Int]),
                    "to_real" if n == 1 => common(op, &sorts, &[Int]).map(|_| Real),
                    "to_int" if n == 1 => common(op, &sorts, &[Real]).map(|_| Int),
                    "is_int" if n == 1 => common(op, &sorts, &[Real]).map(|_| Bool),
                    "<" | "<=" | ">" | ">=" if n >= 2 => common(op, &sorts, &arith).map(|_| Bool),
                    "select" => match sorts.as_slice() {
                        [Arr, Int] => Ok(Int),
                        _ => Err(format!("`select` applied to {sorts:?}")),
                    },
                    "store" => match sorts.as_slice() {
                        [Arr, Int, Int] => Ok(Arr),
                        _ => Err(format!("`store` applied to {sorts:?}")),
                    },
                    _ => Err(format!("`{op}` applied to {sorts:?}")),
                }
            }
        }
    }
}

/// Scripts about `div` by zero, for solvers to decide: SMT-LIB makes it an
/// unspecified function of the dividend, independent of `/` and `mod`.
#[cfg(any(feature = "z3", feature = "cvc5-parser"))]
const DIVISION_BY_ZERO: [&str; 9] = [
            // `div` by zero is independent of `/` and `mod` by zero.
            "(declare-const x Int) (assert (= (/ (to_real x) 0.0) 0.5)) (assert (= (div x 0) 7))",
            "(declare-const x Int) (assert (= (mod x 0) 1)) (assert (= (div x 0) 7))",
            "(assert (= (div 3 0) 5)) (assert (= (div 4 0) 6))",
            // It is a function: the same dividend, the same value.
            "(declare-const x Int) (assert (not (= (div x 0) (div x 0))))",
            "(declare-const y Int) (assert (= y 0)) (assert (not (= (div 3 y) (div 3 0))))",
            "(declare-const y Int) (declare-const z Int) (assert (= y z 0)) (assert (not (= (div 3 y) (div 3 z))))",
            "(declare-const y Int) (assert (= (div 3 y) 7)) (assert (= (div 4 y) 9))",
            "(declare-const y Int) (assert (= (div 6 y) 3))",
            "(declare-const y Int) (assert (= (div 6 y) 4))",
        ];

/// Z3 reads printed scripts, and agrees with this crate's own translation
/// on whether they are satisfiable.
#[cfg(feature = "z3")]
mod z3 {
    use proptest::prelude::*;

    use super::fail;
    use crate::smt::printer::print_script;
    use crate::smt::z3::Z3;
    use crate::smt::{is_sat, SatResult, Script, SmtSolver};
    use crate::syntax::testing::{lira_formula, with_fixture};

    const TIMEOUT: u32 = 2_000;

    /// Z3's verdict on `src`, read as text.
    fn z3_on_text(src: &str) -> Result<SatResult, TestCaseError> {
        let text = ::z3::Solver::new();
        let mut params = ::z3::Params::new();
        params.set_u32("timeout", TIMEOUT);
        text.set_params(&params)
            .map_err(|e| fail(format!("{e:?}")))?;
        text.load_smtlib2(src)
            .map_err(|e| fail(format!("{src}: {e:?}")))?;
        Ok(match text.check() {
            ::z3::SatResult::Sat => SatResult::Sat,
            ::z3::SatResult::Unsat => SatResult::Unsat,
            ::z3::SatResult::Unknown => SatResult::Unknown,
        })
    }

    /// Division by zero means what it means in SMT-LIB, as Z3 reads it.
    #[test]
    fn z3_agrees_on_division_by_zero() -> Result<(), TestCaseError> {
        for src in super::DIVISION_BY_ZERO {
            let expected = z3_on_text(src)?;
            prop_assert_ne!(expected, SatResult::Unknown, "{}", src);
            with_fixture(|fx| {
                let script = crate::smt::parser::parse_script(&mut fx.ctx, src).map_err(fail)?;
                let formulas: Vec<_> = script.assertions().collect();
                let mut solver = SmtSolver::with_backend(Z3::default());
                solver.set_timeout(Some(TIMEOUT)).map_err(fail)?;
                let verdict =
                    crate::smt::Solver::check(&mut solver, &fx.ctx, &formulas).map_err(fail)?;
                prop_assert_eq!(verdict, expected, "{}", src);
                Ok(())
            })?;
        }
        Ok(())
    }

    proptest! {
        #![proptest_config(ProptestConfig::with_cases(64))]

        #[test]
        fn z3_agrees_on_printed_scripts(phi in lira_formula(true)) {
            with_fixture(|fx| {
                let open = fx.formula(&phi);
                let closed = fx.close(open);
                let script = Script { commands: vec![crate::smt::Command::Assert(closed)] };
                let printed = print_script(&fx.ctx, &script).map_err(fail)?;

                let from_text = z3_on_text(&printed)?;

                let mut solver = SmtSolver::with_backend(Z3::default());
                solver.set_timeout(Some(TIMEOUT)).map_err(fail)?;
                let direct = is_sat(&mut solver, &fx.ctx, closed).map_err(fail)?;
                if from_text != SatResult::Unknown && direct != SatResult::Unknown {
                    prop_assert_eq!(from_text, direct, "{}", printed);
                }
                Ok(())
            })?;
        }
    }
}

/// cvc5, whose SMT-LIB parser is stricter than Z3's (it does not let an
/// `Int` stand for a `Real`), reads printed scripts and agrees with this
/// crate's own translation on whether they are satisfiable.
#[cfg(feature = "cvc5-parser")]
mod cvc5 {
    use ::cvc5 as api;
    use proptest::prelude::*;

    use super::fail;
    use crate::smt::cvc5::Cvc5;
    use crate::smt::printer::print_script;
    use crate::smt::{Command, SatResult, Script, SmtSolver, Solver};
    use crate::syntax::testing::{lira_formula, with_fixture};

    const TIMEOUT: u32 = 2_000;

    /// cvc5's verdict on the script `src`, which must end with one
    /// `check-sat`: read and run by a fresh solver.
    fn cvc5_on_text(src: &str) -> Result<SatResult, TestCaseError> {
        let error = |e: api::Error| fail(format!("{src}: {e}"));
        let tm = api::TermManager::new();
        let mut solver = api::Solver::new(&tm);
        solver
            .set_option("tlimit-per", &TIMEOUT.to_string())
            .map_err(error)?;
        solver.set_logic("ALL").map_err(error)?;
        let mut symbols = api::SymbolManager::new(&tm);
        let mut parser = api::InputParser::new(&mut solver, &mut symbols);
        parser
            .set_str_input(api::InputLanguage::SmtLib26, src, "printed")
            .map_err(error)?;
        let mut last = String::new();
        while let Some(command) = parser.next_command().map_err(error)? {
            last = parser.invoke(&command).map_err(error)?;
        }
        // `unknown` may be followed by a reason, as in `unknown (INCOMPLETE)`.
        match last.split_whitespace().next().unwrap_or_default() {
            "sat" => Ok(SatResult::Sat),
            "unsat" => Ok(SatResult::Unsat),
            "unknown" => Ok(SatResult::Unknown),
            other => Err(fail(format!("{src}: cvc5 said `{other}`"))),
        }
    }

    /// This crate's verdict on the assertions of `script`, with cvc5.
    fn direct<'id>(
        ctx: &crate::syntax::Context<'id>,
        script: &Script<'id>,
    ) -> Result<SatResult, TestCaseError> {
        let formulas: Vec<_> = script.assertions().collect();
        let mut solver = SmtSolver::with_backend(Cvc5::default());
        solver.set_timeout(Some(TIMEOUT)).map_err(fail)?;
        solver.check(ctx, &formulas).map_err(fail)
    }

    proptest! {
        #![proptest_config(ProptestConfig::with_cases(64))]

        #[test]
        fn cvc5_agrees_on_printed_scripts(phi in lira_formula(true)) {
            with_fixture(|fx| {
                let open = fx.formula(&phi);
                let closed = fx.close(open);
                let script = Script { commands: vec![Command::Assert(closed), Command::CheckSat] };
                let printed = print_script(&fx.ctx, &script).map_err(fail)?;
                let from_text = cvc5_on_text(&printed)?;
                let direct = direct(&fx.ctx, &script)?;
                if from_text != SatResult::Unknown && direct != SatResult::Unknown {
                    prop_assert_eq!(from_text, direct, "{}", printed);
                }
                Ok(())
            })?;
        }
    }

    /// Division by zero means what it means in SMT-LIB, as cvc5 reads it.
    #[test]
    fn cvc5_agrees_on_division_by_zero() -> Result<(), TestCaseError> {
        for src in super::DIVISION_BY_ZERO {
            let src = format!("{src} (check-sat)");
            let expected = cvc5_on_text(&src)?;
            prop_assert_ne!(expected, SatResult::Unknown, "{}", src);
            with_fixture(|fx| {
                let script = crate::smt::parser::parse_script(&mut fx.ctx, &src).map_err(fail)?;
                prop_assert_eq!(direct(&fx.ctx, &script)?, expected, "{}", src);
                Ok(())
            })?;
        }
        Ok(())
    }
}
