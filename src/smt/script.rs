//! SMT-LIB scripts: the commands that [`parser`](super::parser) reads and
//! [`printer`](super::printer) writes.

use super::SatResult;
use crate::syntax::{Expr, Formula, Symbol};

/// An SMT-LIB script: a sequence of commands.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct Script<'id> {
    /// The commands, in order.
    pub commands: Vec<Command<'id>>,
}

/// An SMT-LIB command.
///
/// Definitions (`define-fun` and `:named` terms) have no command of their
/// own: the parser expands each use of a defined name into its definition.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Command<'id> {
    /// `(set-logic logic)`.
    SetLogic(String),
    /// `(set-info keyword value)`: the keyword (with its leading `:`) and
    /// the value's source text, if it has one.
    SetInfo(String, Option<String>),
    /// `(set-option keyword value)`, as for [`Command::SetInfo`].
    SetOption(String, Option<String>),
    /// `(declare-const ...)` or `(declare-fun ...)`: the symbol declared,
    /// whose name and type are in the context.
    Declare(Symbol<'id>),
    /// `(assert formula)`.
    Assert(Formula<'id>),
    /// `(check-sat)`.
    CheckSat,
    /// `(check-sat-assuming (formula ...))`.
    CheckSatAssuming(Vec<Formula<'id>>),
    /// `(push n)`.
    Push(u32),
    /// `(pop n)`.
    Pop(u32),
    /// `(get-model)`.
    GetModel,
    /// `(get-value (term ...))`.
    GetValue(Vec<Expr<'id>>),
    /// `(echo "text")`: the text, unescaped.
    Echo(String),
    /// `(reset)`.
    Reset,
    /// `(reset-assertions)`.
    ResetAssertions,
    /// `(exit)`.
    Exit,
    /// A command that only queries the solver and does not change the
    /// meaning of the rest of the script (`get-info`, `get-option`,
    /// `get-assertions`, `get-assignment`, `get-proof`, `get-unsat-core`,
    /// `get-unsat-assumptions`), as source text.
    Query(String),
}

impl<'id> Script<'id> {
    /// The script that asserts each of `formulas` and then checks
    /// satisfiability.
    pub fn from_assertions(formulas: impl IntoIterator<Item = Formula<'id>>) -> Self {
        let mut commands: Vec<Command<'id>> = formulas.into_iter().map(Command::Assert).collect();
        commands.push(Command::CheckSat);
        Self { commands }
    }

    /// Every asserted formula, in order. This ignores `push`, `pop` and
    /// `reset`, so it is the set of assertions at a `check-sat` only for a
    /// script that does not use them.
    pub fn assertions(&self) -> impl Iterator<Item = Formula<'id>> + '_ {
        self.commands.iter().filter_map(|c| match c {
            Command::Assert(f) => Some(*f),
            _ => None,
        })
    }

    /// The expected answer that the script records with
    /// `(set-info :status ...)`, as benchmarks do, if it records one.
    pub fn status(&self) -> Option<SatResult> {
        self.commands.iter().rev().find_map(|c| match c {
            Command::SetInfo(keyword, Some(value)) if keyword == ":status" => {
                match value.as_str() {
                    "sat" => Some(SatResult::Sat),
                    "unsat" => Some(SatResult::Unsat),
                    "unknown" => Some(SatResult::Unknown),
                    _ => None,
                }
            }
            _ => None,
        })
    }
}
