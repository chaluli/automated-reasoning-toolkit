//! Strategy improvement: who wins a game, by improving skeletons for its
//! players against each other's counter-strategies, level by level of the
//! play.

use std::fmt;

use super::counter::{move_value, Counter};
use super::game::Game;
use super::skeleton::{simple, Choice, Skeleton};
use super::{GameError, ModelBased, MoveSelector};
use crate::interpretation::{EvalError, Interpretation};
use crate::quantifier::ProjectionError;
use crate::smt::{self, SatResult, Solver};
use crate::syntax::{substitute, Context, Expr, Formula, Typ};

/// An error from [`StrategyImprovement`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum SolveError {
    /// The game or a skeleton is not well-formed.
    Game(GameError),
    /// The game has parameters (symbols it does not bind), whose values
    /// would decide who wins.
    Parameters {
        /// A symbol the game mentions but does not bind, as displayed.
        symbol: String,
    },
    /// A formula symbol cannot be quantified (a function symbol).
    Unsupported(String),
    /// Choosing a move failed: typically, a variable occurs outside linear
    /// arithmetic (or an `Int` variable is compared with reals).
    Projection(ProjectionError),
    /// A literal of an implicant is not one strategy improvement handles: an
    /// array equation, or an application of a function symbol.
    Literal(String),
    /// The solver failed.
    Solver(smt::Error),
    /// A formula could not be evaluated in a model.
    Eval(EvalError),
    /// The solver answered `Unknown`, with its reason if it gave one.
    Unknown(Option<String>),
    /// A model of a skeleton's losing formula gave no counter-strategy, or a
    /// counter-strategy added no plays: the solver's model is wrong, or
    /// there is a bug.
    NoProgress,
}

impl fmt::Display for SolveError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Game(e) => write!(f, "{e}"),
            Self::Parameters { symbol } => write!(f, "the game does not bind {symbol}"),
            Self::Unsupported(what) => write!(f, "unsupported: {what}"),
            Self::Projection(e) => write!(f, "{e}"),
            Self::Literal(lit) => write!(f, "unsupported literal {lit}"),
            Self::Solver(e) => write!(f, "{e}"),
            Self::Eval(e) => write!(f, "{e}"),
            Self::Unknown(Some(reason)) => write!(f, "solver answered unknown: {reason}"),
            Self::Unknown(None) => write!(f, "solver answered unknown"),
            Self::NoProgress => write!(f, "strategy improvement made no progress"),
        }
    }
}

impl std::error::Error for SolveError {}

impl From<GameError> for SolveError {
    fn from(e: GameError) -> Self {
        Self::Game(e)
    }
}

impl From<ProjectionError> for SolveError {
    fn from(e: ProjectionError) -> Self {
        Self::Projection(e)
    }
}

impl From<smt::Error> for SolveError {
    fn from(e: smt::Error) -> Self {
        Self::Solver(e)
    }
}

impl From<EvalError> for SolveError {
    fn from(e: EvalError) -> Self {
        Self::Eval(e)
    }
}

/// The winner of a game, with a winning skeleton: for SAT in the game, or
/// for UNSAT (that is, for SAT in the [negated](Game::negate) game).
#[derive(Debug)]
pub enum Winner<'id> {
    /// The formula is satisfiable: a winning skeleton for the game.
    Sat(Skeleton<'id>),
    /// The formula is unsatisfiable: a winning skeleton for the negated
    /// game.
    Unsat(Skeleton<'id>),
}

/// Check that `game` is well-formed and binds every symbol it mentions.
///
/// # Errors
///
/// Returns [`SolveError::Game`] if `game` is not well-formed, and
/// [`SolveError::Parameters`] if it mentions a symbol it does not bind.
pub(super) fn check_closed<'id>(ctx: &Context<'id>, game: &Game<'id>) -> Result<(), SolveError> {
    game.check(ctx)?;
    let bound = game.bound();
    match game.symbols(ctx).into_iter().find(|s| !bound.contains(s)) {
        Some(s) => Err(SolveError::Parameters {
            symbol: ctx.show_symbol(s).to_string(),
        }),
        None => Ok(()),
    }
}

/// The game of the existential closure of `formula`, as
/// [`StrategyImprovement::simsat`] plays it.
///
/// # Errors
///
/// Returns [`SolveError::Unsupported`] if `formula` mentions a function
/// symbol or has ill-typed free variables, and [`SolveError::Game`] if it
/// cannot be normalised into a game.
pub(super) fn close<'id>(
    ctx: &mut Context<'id>,
    formula: Formula<'id>,
) -> Result<Game<'id>, SolveError> {
    // Free variables become fresh constants, which are closed below.
    let free = ctx
        .free_vars(formula)
        .map_err(|e| SolveError::Unsupported(format!("{e:?}")))?;
    let mut constants_of_vars = Vec::new();
    for (i, typ) in free {
        let sym = ctx.mk_symbol(&format!("v{i}"), Typ::from(typ));
        #[expect(clippy::expect_used, reason = "a fresh first-order symbol")]
        let constant = ctx.mk_const(sym).expect("a constant");
        constants_of_vars.push((i, constant));
    }
    let closed = match constants_of_vars.first() {
        None => formula,
        Some(&(_, fallback)) => {
            let at = |i: u32, _| {
                let found = constants_of_vars.iter().find(|(j, _)| *j == i);
                // Unreachable: every free variable has a constant.
                found.map_or(fallback, |(_, c)| *c)
            };
            match substitute(ctx, &at, formula.into()) {
                Ok(Expr::Formula(f)) => f,
                _ => {
                    return Err(SolveError::Unsupported(
                        "ill-typed free variables".to_string(),
                    ))
                }
            }
        }
    };
    let constants = ctx.symbols(closed);
    if let Some(f) = constants
        .iter()
        .find(|s| matches!(ctx.typ_symbol(**s), Typ::Fun(..)))
    {
        return Err(SolveError::Unsupported(format!(
            "function symbol {}",
            ctx.show_symbol(*f)
        )));
    }
    let miniscoped = crate::syntax::transform::miniscope(ctx, closed);
    let mut game = Game::normalize(ctx, miniscoped)?;
    for c in constants.into_iter().rev() {
        game = Game::Exists(c, Box::new(game));
    }
    Ok(game)
}

/// What a level of strategy improvement does with a counter-strategy to its
/// active player's skeleton (see [`StrategyImprovement`]).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Step {
    /// Add it to the opponent's skeleton for the rest of the game, and
    /// counter that in turn. Always taking this step is global strategy
    /// improvement (Farzan and Kincaid, POPL 2018).
    Global,
    /// Fix the opponent's first block of choices to the counter-strategy's
    /// and solve the rest of the game, at those values, one level down,
    /// with the rest of the counter-strategy as the opponent's first
    /// skeleton. Always taking this step is local, fine-grained strategy
    /// improvement (Murphy and Kincaid, CAV 2024).
    Local,
}

/// Chooses the [`Step`] of each round (from 0) of each level (from depth 0,
/// the whole game). Every schedule gives correct answers; they differ in
/// how fast they find them. A [`Step`] is the schedule that always takes
/// that step, and a closure `FnMut(depth, round) -> Step` is a schedule.
pub trait Schedule {
    /// The step to take in round `round` of a level at depth `depth`.
    fn step(&mut self, depth: usize, round: usize) -> Step;
}

impl Schedule for Step {
    fn step(&mut self, _depth: usize, _round: usize) -> Step {
        *self
    }
}

impl<F: FnMut(usize, usize) -> Step> Schedule for F {
    fn step(&mut self, depth: usize, round: usize) -> Step {
        self(depth, round)
    }
}

/// What a run of [`StrategyImprovement::winner`] did.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct Stats {
    /// Counter-strategies computed.
    pub counters: usize,
    /// Levels solved (the whole game, and each subgame of a
    /// [`Step::Local`]).
    pub levels: usize,
    /// The deepest level (the whole game is at depth 0).
    pub max_depth: usize,
}

/// Strategy improvement, with moves chosen by a [`MoveSelector`] and steps
/// (global or local, mixed freely) by a [`Schedule`].
///
/// A level solves a game (the whole game, or a subgame with its parameters
/// fixed to values) for an *active* player, which keeps a skeleton for it,
/// starting from [`Skeleton::simple`] at the top; at the top, the active
/// player is the one that does not move first. Each round, a model of the
/// active player's losing formula gives a counter-strategy for the
/// opponent (see [`counter_strategy`](super::counter_strategy)); if there
/// is none, the active player wins. Otherwise the round takes the
/// schedule's step:
/// - [`Step::Global`]: the counter-strategy joins a skeleton the opponent
///   keeps at this level. If nothing counters that, the opponent wins;
///   otherwise the counter to it joins the active player's skeleton.
/// - [`Step::Local`]: the opponent's first block of choices is fixed to the
///   counter-strategy's, and the rest of the game is solved one level
///   down, with the roles swapped. If the opponent wins there, it wins
///   here (playing that block first); otherwise the active player's
///   winning skeleton for the rest joins its skeleton after that block.
///
/// Every round adds plays to a skeleton, which ends when moves can be
/// chosen in finitely many ways (as by [`ModelBased`]).
///
/// The solver holds the losing formulas of every level (each player's
/// enabled by an assumption of its own), and is left as it was.
#[derive(Debug)]
pub struct StrategyImprovement<S, M = ModelBased, P = Step> {
    solver: S,
    select: M,
    schedule: P,
    stats: Stats,
}

impl<S> StrategyImprovement<S> {
    /// Strategy improvement with `solver`, [`ModelBased`] moves and only
    /// [`Step::Global`].
    pub fn new(solver: S) -> Self {
        Self {
            solver,
            select: ModelBased,
            schedule: Step::Global,
            stats: Stats::default(),
        }
    }
}

impl<S, M, P> StrategyImprovement<S, M, P> {
    /// Choose moves with `select` instead.
    pub fn select<N>(self, select: N) -> StrategyImprovement<S, N, P> {
        StrategyImprovement {
            solver: self.solver,
            select,
            schedule: self.schedule,
            stats: self.stats,
        }
    }

    /// Choose steps with `schedule` instead.
    pub fn schedule<Q>(self, schedule: Q) -> StrategyImprovement<S, M, Q> {
        StrategyImprovement {
            solver: self.solver,
            select: self.select,
            schedule,
            stats: self.stats,
        }
    }

    /// What the last run did.
    pub fn stats(&self) -> &Stats {
        &self.stats
    }

    /// The solver, to add assertions to or inspect between runs.
    pub fn solver_mut(&mut self) -> &mut S {
        &mut self.solver
    }
}

impl<'id, S: Solver<'id>, M: MoveSelector<'id>, P: Schedule> StrategyImprovement<S, M, P> {
    /// Who wins `game`, which must bind every symbol it mentions, with a
    /// winning skeleton.
    ///
    /// # Errors
    ///
    /// Returns [`SolveError::Game`] if `game` is not well-formed,
    /// [`SolveError::Parameters`] if it has parameters,
    /// [`SolveError::Projection`] if a move cannot be chosen (see
    /// [`MoveSelector`]), [`SolveError::Literal`] if an implicant has a
    /// literal other than a linear arithmetic or Boolean one,
    /// [`SolveError::Solver`] if the solver fails, [`SolveError::Unknown`]
    /// if it answers `Unknown`, [`SolveError::Eval`] if a formula cannot be
    /// evaluated in one of its models, and [`SolveError::NoProgress`] if a
    /// model of a losing formula gives no counter-strategy or a
    /// counter-strategy adds no plays (a wrong model, or a bug).
    pub fn winner(
        &mut self,
        ctx: &mut Context<'id>,
        game: &Game<'id>,
    ) -> Result<Winner<'id>, SolveError> {
        check_closed(ctx, game)?;
        self.stats = Stats::default();
        let negated = game.negate(ctx);
        // The player that moves second is active: then the first block of
        // a counter-strategy is the opponent's first move.
        let sat_first = matches!(game, Game::Exists(..) | Game::Or(..));
        let (active, opponent) = if sat_first {
            (&negated, game)
        } else {
            (game, &negated)
        };
        let skeleton = simple(ctx, active)?;
        let mut run = Run {
            ctx,
            solver: &mut self.solver,
            select: &mut self.select,
            schedule: &mut self.schedule,
            stats: &mut self.stats,
        };
        let outcome = run.solve(0, &Interpretation::new(), active, opponent, skeleton)?;
        Ok(match (outcome, sat_first) {
            (Outcome::Active(s), false) | (Outcome::Opponent(s), true) => Winner::Sat(s),
            (Outcome::Active(s), true) | (Outcome::Opponent(s), false) => Winner::Unsat(s),
        })
    }

    /// Is `formula` satisfiable? Decided by [`StrategyImprovement::winner`]
    /// on the game of its existential closure: free variables and
    /// constants are existentially quantified, then the formula is
    /// [miniscoped](crate::syntax::transform::miniscope) and
    /// [normalised](Game::normalize).
    ///
    /// A solver answering `Unknown` gives [`SatResult::Unknown`], not an
    /// error.
    ///
    /// # Errors
    ///
    /// As [`StrategyImprovement::winner`] (but for [`SolveError::Unknown`]),
    /// and [`SolveError::Unsupported`] if `formula` mentions a function
    /// symbol.
    pub fn simsat(
        &mut self,
        ctx: &mut Context<'id>,
        formula: Formula<'id>,
    ) -> Result<SatResult, SolveError> {
        let game = close(ctx, formula)?;
        match self.winner(ctx, &game) {
            Ok(Winner::Sat(_)) => Ok(SatResult::Sat),
            Ok(Winner::Unsat(_)) => Ok(SatResult::Unsat),
            Err(SolveError::Unknown(_)) => Ok(SatResult::Unknown),
            Err(e) => Err(e),
        }
    }
}

/// Is `formula` satisfiable? [`StrategyImprovement::simsat`] with the
/// defaults of [`StrategyImprovement::new`].
///
/// # Errors
///
/// As [`StrategyImprovement::simsat`].
pub fn simsat<'id>(
    ctx: &mut Context<'id>,
    solver: &mut impl Solver<'id>,
    formula: Formula<'id>,
) -> Result<SatResult, SolveError> {
    StrategyImprovement::new(solver).simsat(ctx, formula)
}

/// Who wins a level, with a winning skeleton: for the active player in its
/// game, or for the opponent in the other.
enum Outcome<'id> {
    Active(Skeleton<'id>),
    Opponent(Skeleton<'id>),
}

/// A player at a level: its game, its skeleton, and the assumption that
/// enables the skeleton's losing formula in the solver.
struct Side<'g, 'id> {
    game: &'g Game<'id>,
    skeleton: Skeleton<'id>,
    enabled: Formula<'id>,
}

struct Run<'a, 'id, S, M, P> {
    ctx: &'a mut Context<'id>,
    solver: &'a mut S,
    select: &'a mut M,
    schedule: &'a mut P,
    stats: &'a mut Stats,
}

impl<'id, S: Solver<'id>, M: MoveSelector<'id>, P: Schedule> Run<'_, 'id, S, M, P> {
    /// Who wins `game`, for the active player with `skeleton` as its first
    /// skeleton, against `opponent` (its negation), when the games'
    /// parameters have the values of `params`.
    fn solve(
        &mut self,
        depth: usize,
        params: &Interpretation<'id>,
        game: &Game<'id>,
        opponent: &Game<'id>,
        skeleton: Skeleton<'id>,
    ) -> Result<Outcome<'id>, SolveError> {
        crate::stack::grow(|| {
            self.stats.levels += 1;
            self.stats.max_depth = self.stats.max_depth.max(depth);
            self.solver.push()?;
            let result = self.level(depth, params, game, opponent, skeleton);
            let popped = self.solver.pop(1);
            let outcome = result?;
            popped?;
            Ok(outcome)
        })
    }

    fn level(
        &mut self,
        depth: usize,
        params: &Interpretation<'id>,
        game: &Game<'id>,
        opponent: &Game<'id>,
        skeleton: Skeleton<'id>,
    ) -> Result<Outcome<'id>, SolveError> {
        let mut active = self.side(params, game, skeleton)?;
        let mut passive: Option<Side<'_, 'id>> = None;
        let mut round = 0;
        loop {
            let Some(counter) = self.counter(params, &active, opponent)? else {
                return Ok(Outcome::Active(active.skeleton));
            };
            match self.schedule.step(depth, round) {
                Step::Global => {
                    let passive_side = match passive.take() {
                        None => self.side(params, opponent, counter)?,
                        Some(mut side) => {
                            self.extend(params, &mut side, &[], counter)?;
                            side
                        }
                    };
                    let Some(back) = self.counter(params, &passive_side, game)? else {
                        return Ok(Outcome::Opponent(passive_side.skeleton));
                    };
                    self.extend(params, &mut active, &[], back)?;
                    passive = Some(passive_side);
                }
                Step::Local => {
                    let (prefix, rest) = counter.into_prefix();
                    let (values, sub, sub_opponent) =
                        self.after(params, &prefix, game, opponent)?;
                    match self.solve(depth + 1, &values, sub_opponent, sub, rest)? {
                        Outcome::Active(won) => {
                            return Ok(Outcome::Opponent(Skeleton::with_prefix(prefix, won)));
                        }
                        Outcome::Opponent(won) => self.extend(params, &mut active, &prefix, won)?,
                    }
                }
            }
            round += 1;
        }
    }

    /// The parameters' values after the choices of `prefix` (the
    /// opponent's), and the subgames there.
    fn after<'g>(
        &self,
        params: &Interpretation<'id>,
        prefix: &[Choice<'id>],
        game: &'g Game<'id>,
        opponent: &'g Game<'id>,
    ) -> Result<(Interpretation<'id>, &'g Game<'id>, &'g Game<'id>), SolveError> {
        let mismatch = || {
            SolveError::Game(GameError::Mismatch(
                "a counter-strategy for another game".into(),
            ))
        };
        let mut values = params.clone();
        let (mut sub, mut sub_opponent) = (game, opponent);
        for choice in prefix {
            if let Choice::Move(x, mv) = choice {
                let v = move_value(self.ctx, &values, mv)?;
                values
                    .insert(self.ctx, *x, v)
                    .map_err(|e| SolveError::Solver(smt::Error::Value(e)))?;
            }
            sub = sub.child(choice).ok_or_else(mismatch)?;
            sub_opponent = sub_opponent.child(choice).ok_or_else(mismatch)?;
        }
        Ok((values, sub, sub_opponent))
    }

    /// A player with `skeleton` for `game`, its losing formula asserted.
    fn side<'g>(
        &mut self,
        params: &Interpretation<'id>,
        game: &'g Game<'id>,
        skeleton: Skeleton<'id>,
    ) -> Result<Side<'g, 'id>, SolveError> {
        let flag = self.ctx.mk_symbol("enabled", Typ::Bool);
        let enabled = match self.ctx.mk_const(flag) {
            Ok(Expr::Formula(f)) => f,
            // Unreachable: a Boolean constant is a formula.
            _ => self.ctx.mk_false(),
        };
        let losing = skeleton.losing_formula(self.ctx, game)?;
        let side = Side {
            game,
            skeleton,
            enabled,
        };
        self.assert(params, &side, &[losing])?;
        Ok(side)
    }

    /// Add the plays of `other` to the side's skeleton, at the end of
    /// `path`.
    ///
    /// # Errors
    ///
    /// Returns [`SolveError::NoProgress`] if none of the plays are new, and
    /// [`SolveError::Game`] if `other` does not fit there, and
    /// [`SolveError::Solver`] if the solver fails to take the new losing
    /// formulas.
    fn extend(
        &mut self,
        params: &Interpretation<'id>,
        side: &mut Side<'_, 'id>,
        path: &[Choice<'id>],
        other: Skeleton<'id>,
    ) -> Result<(), SolveError> {
        let plays = side.skeleton.plays();
        let added = side.skeleton.extend_at(self.ctx, side.game, path, other)?;
        if side.skeleton.plays() == plays {
            return Err(SolveError::NoProgress);
        }
        self.assert(params, side, &added)
    }

    /// A skeleton for the opponent, in `opponent`, that beats the side's,
    /// or `None` if the side's wins.
    fn counter(
        &mut self,
        params: &Interpretation<'id>,
        side: &Side<'_, 'id>,
        opponent: &Game<'id>,
    ) -> Result<Option<Skeleton<'id>>, SolveError> {
        match self.solver.check(self.ctx, &[side.enabled])? {
            SatResult::Unsat => return Ok(None),
            SatResult::Unknown => return Err(SolveError::Unknown(self.solver.reason_unknown())),
            SatResult::Sat => {}
        }
        self.stats.counters += 1;
        let mut model = self.solver.model(self.ctx)?;
        for (s, v) in params.iter() {
            model
                .insert(self.ctx, s, v.clone())
                .map_err(|e| SolveError::Solver(smt::Error::Value(e)))?;
        }
        model.set_complete(true);
        let mut counter = Counter {
            ctx: self.ctx,
            select: self.select,
        };
        match counter.beat(&mut model, opponent, &side.skeleton)? {
            Some((_, skeleton)) => Ok(Some(skeleton)),
            // The model's skolems should give a play the skeleton loses.
            None => Err(SolveError::NoProgress),
        }
    }

    /// Assert `formulas`, at the values of `params`, under the side's
    /// assumption.
    fn assert(
        &mut self,
        params: &Interpretation<'id>,
        side: &Side<'_, 'id>,
        formulas: &[Formula<'id>],
    ) -> Result<(), SolveError> {
        let mut guarded = Vec::with_capacity(formulas.len());
        for f in formulas {
            let at_params = match params.substitute(self.ctx, (*f).into()) {
                Expr::Formula(f) => f,
                // Unreachable: substitution preserves sorts.
                Expr::ArithTerm(_) | Expr::ArrTerm(_) => *f,
            };
            guarded.push(self.ctx.mk_if(side.enabled, at_params));
        }
        self.solver.add(self.ctx, &guarded)?;
        Ok(())
    }
}
