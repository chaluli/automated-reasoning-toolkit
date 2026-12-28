//! Counter-strategies: from a model in which a skeleton loses, a skeleton
//! for the opponent that beats it.

use hashbrown::HashSet;

use super::game::Game;
use super::skeleton::{simple, Move, Skeleton};
use super::{GameError, SolveError};
use crate::interpretation::{Interpretation, Scalar, Value};
use crate::linalg::affine::const_of_linterm;
use crate::num::QQ;
use crate::quantifier::integer::int_term;
use crate::quantifier::linear::{linearize_literal, substitute};
use crate::quantifier::virtual_term::real_term;
use crate::quantifier::{value, Constraint, ProjectionError};
use crate::smt;
use crate::syntax::{Atom, Context, Formula, FormulaView, Proposition, Symbol, Typ};

/// How a player chooses its move at an `Exists` of a counter-strategy:
/// given a model and linear constraints that hold in it (and mention `x`
/// and symbols bound above it), a move for `x` that keeps the constraints
/// true in the model when substituted for `x`.
///
/// Strategy improvement terminates if, for any given constraints, a
/// selector has finitely many possible answers whatever the model.
pub trait MoveSelector<'id> {
    /// A move for `x` that keeps `constraints`, which hold in `model`,
    /// true in `model` when substituted for `x`.
    ///
    /// # Errors
    ///
    /// Returns a [`ProjectionError`] if no move can be chosen: for
    /// [`ModelBased`], if `x` is not an `Int`, `Real` or `Bool` symbol (as
    /// [`ProjectionError::NotReal`]), if `model` lacks a value it needs,
    /// or as [`select_real_term`](crate::quantifier::select_real_term) and
    /// [`mbp_int_term`](crate::quantifier::mbp_int_term) do.
    fn select(
        &mut self,
        ctx: &mut Context<'id>,
        model: &Interpretation<'id>,
        x: Symbol<'id>,
        constraints: &[Constraint],
    ) -> Result<Move, ProjectionError>;
}

/// The default [`MoveSelector`]: model-based projection.
/// [`select_real_term`](crate::quantifier::select_real_term) for a `Real`
/// symbol, [`mbp_int_term`](crate::quantifier::mbp_int_term) for an `Int`
/// one, and the model's value for a `Bool` one.
#[derive(Debug, Clone, Copy, Default)]
pub struct ModelBased;

impl<'id> MoveSelector<'id> for ModelBased {
    fn select(
        &mut self,
        ctx: &mut Context<'id>,
        model: &Interpretation<'id>,
        x: Symbol<'id>,
        constraints: &[Constraint],
    ) -> Result<Move, ProjectionError> {
        match ctx.typ_symbol(x) {
            Typ::Real => Ok(Move::Real(real_term(ctx, model, x, constraints)?)),
            Typ::Int => Ok(Move::Int(int_term(ctx, model, x, constraints)?)),
            Typ::Bool => match model.constant(ctx, x) {
                Some(Scalar::Bool(b)) => Ok(Move::Bool(b)),
                _ => Err(ProjectionError::Unbound {
                    symbol: ctx.show_symbol(x).to_string(),
                }),
            },
            _ => Err(ProjectionError::NotReal {
                symbol: ctx.show_symbol(x).to_string(),
            }),
        }
    }
}

/// A counter-strategy to `skeleton`, a skeleton for `game`: a skeleton for
/// the opponent (in the [negated](Game::negate) game) that beats it, built
/// along the play that `skeleton` loses from `model`, or `None` if it wins
/// from `model`.
///
/// `model` gives the opponent's values at the skeleton's `Forall`s (the
/// skolems' values) and the game's parameters; it is completed with
/// defaults. Moves are chosen by `select`; with [`ModelBased`] (or any
/// selector that keeps its constraints true), the counter-strategy beats
/// every play of `skeleton`, whatever the skeleton's player chooses, for
/// the parameters' values in `model`. At conjuncts the skeleton never
/// reaches, it plays [`Skeleton::simple`].
///
/// # Errors
///
/// Returns [`SolveError::Game`] if `skeleton` is not a skeleton for `game`
/// (see [`Skeleton::check`]), and otherwise errs as
/// [`StrategyImprovement::winner`](super::StrategyImprovement::winner)
/// does for choosing moves: [`SolveError::Projection`] if `select` fails,
/// [`SolveError::Literal`] if an implicant of an atom has a literal other
/// than a linear arithmetic or Boolean one, [`SolveError::Eval`] if an atom
/// cannot be evaluated in `model`, [`SolveError::Solver`] if a move's value
/// does not fit its symbol, and [`SolveError::NoProgress`] if an atom that
/// holds in `model` has no implicant.
pub fn counter_strategy<'id>(
    ctx: &mut Context<'id>,
    select: &mut impl MoveSelector<'id>,
    model: &Interpretation<'id>,
    game: &Game<'id>,
    skeleton: &Skeleton<'id>,
) -> Result<Option<Skeleton<'id>>, SolveError> {
    skeleton.check(ctx, game)?;
    let opponent = game.negate(ctx);
    let mut model = model.clone();
    model.set_complete(true);
    let mut counter = Counter { ctx, select };
    Ok(counter
        .beat(&mut model, &opponent, skeleton)?
        .map(|(_, skel)| skel))
}

/// Builds counter-strategies.
pub(super) struct Counter<'a, 'id, M> {
    pub(super) ctx: &'a mut Context<'id>,
    pub(super) select: &'a mut M,
}

impl<'id, M: MoveSelector<'id>> Counter<'_, 'id, M> {
    /// A skeleton for the opponent in `game` (the negation of the player's
    /// game) that beats the player's `skel` from `model`, in which the
    /// opponent's values at the player's `Forall`s are the skolems'; with
    /// linear constraints that hold in `model` and under which it wins
    /// against each of the player's moves. `None` if the player wins from
    /// `model`.
    ///
    /// The game's symbols bound above get their values in `model` as the
    /// traversal goes.
    pub(super) fn beat(
        &mut self,
        model: &mut Interpretation<'id>,
        game: &Game<'id>,
        skel: &Skeleton<'id>,
    ) -> Result<Option<(Vec<Constraint>, Skeleton<'id>)>, SolveError> {
        crate::stack::grow(|| {
            Ok(match (game, skel) {
                (Game::Atom(f), Skeleton::Leaf) => {
                    if model.evaluate_formula(self.ctx, &[], *f)? {
                        Some((self.cube(model, *f)?, Skeleton::Leaf))
                    } else {
                        None
                    }
                }
                // The opponent's move, where the player's skeleton has its
                // value as a skolem.
                (Game::Exists(x, g), Skeleton::Forall(n)) => {
                    // The model is complete: a skolem it does not constrain (of
                    // a vacuous quantifier, say) has its type's default.
                    let v = match model.constant(self.ctx, n.skolem()) {
                        Some(Scalar::Real(q)) => Value::Real(q),
                        Some(Scalar::Bool(b)) => Value::Bool(b),
                        Some(Scalar::Arr(a)) => Value::Arr(a),
                        None => return Err(self.unbound(n.skolem())),
                    };
                    self.assign(model, *x, v)?;
                    let Some((cube, next)) = self.beat(model, g, n.next())? else {
                        return Ok(None);
                    };
                    let mv = self.select.select(self.ctx, model, *x, &cube)?;
                    let cube = self.substitute(model, *x, &mv, cube)?;
                    Some((cube, Skeleton::exists(*x, mv, next)))
                }
                // The player's moves: the opponent must beat each.
                (Game::Forall(x, g), Skeleton::Exists(n)) => {
                    let mut cube = Vec::new();
                    let mut counter: Option<Skeleton<'id>> = None;
                    for (mv, sub) in n.moves() {
                        let v = self.move_value(model, mv)?;
                        self.assign(model, *x, v)?;
                        let Some((c, next)) = self.beat(model, g, sub)? else {
                            return Ok(None);
                        };
                        cube.extend(self.substitute(model, *x, mv, c)?);
                        let next = Skeleton::forall(self.ctx, *x, next);
                        match &mut counter {
                            Some(counter) => counter.union(next),
                            None => counter = Some(next),
                        }
                    }
                    counter.map(|counter| (dedup(cube), counter))
                }
                // The player chooses a disjunct: the opponent must beat each
                // that it may choose, and plays the others simply.
                (Game::And(gs), Skeleton::Or(n)) => {
                    let mut cube = Vec::new();
                    let mut conjuncts = Vec::with_capacity(gs.len());
                    for (i, g) in gs.iter().enumerate() {
                        match n.get(i) {
                            Some(sub) => {
                                let Some((c, next)) = self.beat(model, g, sub)? else {
                                    return Ok(None);
                                };
                                cube.extend(c);
                                conjuncts.push(next);
                            }
                            None => conjuncts.push(simple(self.ctx, g)?),
                        }
                    }
                    Some((dedup(cube), Skeleton::and(self.ctx, conjuncts)))
                }
                // The opponent chooses a conjunct of the player's: the first it
                // wins.
                (Game::Or(gs), Skeleton::And(n)) => {
                    for (i, (g, (_, sub))) in gs.iter().zip(n.conjuncts()).enumerate() {
                        if let Some((cube, next)) = self.beat(model, g, sub)? {
                            return Ok(Some((cube, Skeleton::or(i, next))));
                        }
                    }
                    None
                }
                _ => {
                    return Err(SolveError::Game(GameError::Mismatch(
                        "a skeleton for another game".to_string(),
                    )))
                }
            })
        })
    }

    fn unbound(&self, s: Symbol<'id>) -> SolveError {
        SolveError::Projection(ProjectionError::Unbound {
            symbol: self.ctx.show_symbol(s).to_string(),
        })
    }

    fn assign(
        &self,
        model: &mut Interpretation<'id>,
        x: Symbol<'id>,
        v: Value<'id>,
    ) -> Result<(), SolveError> {
        model
            .insert(self.ctx, x, v)
            .map_err(|e| SolveError::Solver(smt::Error::Value(e)))?;
        Ok(())
    }

    fn move_value(&self, model: &Interpretation<'id>, mv: &Move) -> Result<Value<'id>, SolveError> {
        move_value(self.ctx, model, mv)
    }

    /// The linear constraints of an implicant of the atom `f`, which holds
    /// in `model`. Boolean literals are left out: they constrain no
    /// numeric move.
    fn cube(
        &mut self,
        model: &Interpretation<'id>,
        f: Formula<'id>,
    ) -> Result<Vec<Constraint>, SolveError> {
        let implicant = model
            .select_implicant(self.ctx, &[], f)?
            .ok_or(SolveError::NoProgress)?;
        let mut cube = Vec::new();
        for lit in implicant {
            let atom = match self.ctx.view_formula(lit) {
                FormulaView::Not(g) => g,
                _ => lit,
            };
            match self.ctx.view_formula(atom) {
                FormulaView::Atom(Atom::Arith(..)) => {
                    linearize_literal(self.ctx, model, None, lit, &mut cube)?;
                }
                FormulaView::True | FormulaView::False => {}
                FormulaView::Proposition(Proposition::App(_, args)) if args.is_empty() => {}
                _ => return Err(SolveError::Literal(self.ctx.display(lit).to_string())),
            }
        }
        Ok(dedup(cube))
    }

    /// `cube` with `mv` for `x`, holding in `model` (in which `x` may have
    /// another value) if `cube` holds with `x` at the move's value. An
    /// `Int` move is first made linear (see `IntVirtualTerm::linearize`),
    /// and floor atoms that mention `x` are made linear again.
    fn substitute(
        &mut self,
        model: &Interpretation<'id>,
        x: Symbol<'id>,
        mv: &Move,
        cube: Vec<Constraint>,
    ) -> Result<Vec<Constraint>, SolveError> {
        let mut side = Vec::new();
        let replacement = match mv {
            Move::Bool(_) => return Ok(cube),
            Move::Real(t) => t.clone(),
            Move::Int(vt) => vt.linearize(self.ctx, model, &mut side)?,
        };
        side.extend(cube);
        Ok(dedup(substitute(self.ctx, model, x, &replacement, side)?))
    }
}

/// The value of `mv` in `model`, which gives values to the symbols it
/// mentions.
pub(super) fn move_value<'id>(
    ctx: &Context<'id>,
    model: &Interpretation<'id>,
    mv: &Move,
) -> Result<Value<'id>, SolveError> {
    Ok(match mv {
        Move::Real(v) => Value::Real(value(ctx, model, v)?),
        Move::Int(vt) => Value::Real(QQ::of_zz(&vt.value(ctx, model)?)),
        Move::Bool(b) => Value::Bool(*b),
    })
}

/// `cube` without repeated or constant constraints (constants hold, as
/// every constraint of a cube holds in its model).
fn dedup(cube: Vec<Constraint>) -> Vec<Constraint> {
    let mut seen = HashSet::new();
    cube.into_iter()
        .filter(|c| const_of_linterm(c.vector()).is_none() && seen.insert(c.clone()))
        .collect()
}
