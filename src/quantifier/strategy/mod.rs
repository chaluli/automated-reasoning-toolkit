//! Strategy improvement: deciding a quantified formula by synthesising a
//! winning strategy in the game it defines.
//!
//! The game plays over the whole formula (quantifiers, conjunctions and
//! disjunctions), not only its quantifier prefix. Two ways of improving
//! strategies are known:
//! - *global* strategy improvement, from Farzan and Kincaid, "Strategy
//!   Synthesis for Linear Arithmetic Games" (POPL 2018), in which each
//!   player improves one strategy for the whole game;
//! - *local* (fine-grained) strategy improvement, from Murphy and Kincaid
//!   (CAV 2024), which fixes the opponent's first block of choices and
//!   solves the rest of the game recursively.
//!
//! Here the two are steps that a [`Schedule`] mixes freely, level by level
//! and round by round; the pure algorithms are the schedules that always
//! take one step. The module provides:
//! - [`Game`]: a formula in the normal form the game is played on;
//! - [`Skeleton`]: a strategy skeleton, a finite set of plays for one
//!   player, with [`Move`]s at existential quantifiers, and its losing
//!   formula, satisfiable exactly when the opponent can beat it;
//! - [`StrategyImprovement`]: who wins a game, with a winning skeleton,
//!   with moves chosen by a [`MoveSelector`] and, level by level of the
//!   play, a [`Schedule`] of global and local [`Step`]s; and [`simsat`],
//!   satisfiability by strategy improvement.

mod counter;
mod game;
mod skeleton;
mod solve;
#[cfg(test)]
mod tests;

use std::fmt;

pub use counter::{counter_strategy, ModelBased, MoveSelector};
pub use game::Game;
pub use skeleton::{AndNode, ExistsNode, ForallNode, Move, OrNode, Skeleton};
pub use solve::{simsat, Schedule, SolveError, Stats, Step, StrategyImprovement, Winner};

/// An error from building or checking a [`Game`] or [`Skeleton`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum GameError {
    /// The formula has free variables.
    NotClosed,
    /// The game is not well-formed (see [`Game::check`]).
    IllFormed(String),
    /// The skeleton is not a skeleton for the game (see
    /// [`Skeleton::check`]).
    Mismatch(String),
    /// A move does not fit the type of the symbol it is for.
    BadMove {
        /// The symbol the move is for, as displayed.
        symbol: String,
    },
    /// A move mentions a bound symbol that is not bound above it.
    OutOfScope {
        /// The symbol the move is for, as displayed.
        symbol: String,
        /// The bound symbol it mentions, as displayed.
        mentions: String,
    },
    /// No moves exist for the symbol's type (arrays).
    Unsupported {
        /// The symbol, as displayed.
        symbol: String,
    },
}

impl fmt::Display for GameError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::NotClosed => write!(f, "formula has free variables"),
            Self::IllFormed(what) => write!(f, "ill-formed game: {what}"),
            Self::Mismatch(what) => write!(f, "skeleton does not fit the game: {what}"),
            Self::BadMove { symbol } => write!(f, "move does not fit the type of {symbol}"),
            Self::OutOfScope { symbol, mentions } => {
                write!(
                    f,
                    "move for {symbol} mentions {mentions}, not bound above it"
                )
            }
            Self::Unsupported { symbol } => write!(f, "no moves for {symbol}"),
        }
    }
}

impl std::error::Error for GameError {}
