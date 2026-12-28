//! Strategy skeletons: finite sets of plays for one player, and the
//! formulas that say whether they win.

use std::collections::BTreeMap;

use super::game::Game;
use super::GameError;
use crate::linalg::affine::{of_linterm, sym_of_dim, term_of_dim, CONST_DIM};
use crate::linalg::QQVector;
use crate::num::{QQ, ZZ};
use crate::quantifier::IntVirtualTerm;
use crate::syntax::{Context, Expr, Formula, Symbol, SymbolMap, SymbolSet, Typ};

/// A move of SAT at an `Exists`: a value for its symbol, as a term over the
/// symbols bound above it and the game's parameters.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub enum Move {
    /// For a `Real` symbol: an affine vector over numeric symbols (see
    /// [`crate::linalg::affine`]).
    Real(QQVector),
    /// For an `Int` symbol: an integer virtual term over numeric symbols.
    Int(IntVirtualTerm),
    /// For a `Bool` symbol.
    Bool(bool),
}

impl Move {
    /// The move that plays zero (or `false`) for a symbol of type `typ`,
    /// if there are moves for it.
    #[must_use]
    pub fn zero(typ: &Typ) -> Option<Self> {
        match typ {
            Typ::Real => Some(Self::Real(QQVector::zero())),
            Typ::Int => Some(Self::Int(IntVirtualTerm::constant(ZZ::zero()))),
            Typ::Bool => Some(Self::Bool(false)),
            Typ::Arr | Typ::Fun(..) => None,
        }
    }

    /// The symbols this move mentions (in its opaque terms too), or `None`
    /// if one of its dimensions is not a symbol or closed term of `ctx`.
    fn symbols<'id>(&self, ctx: &Context<'id>) -> Option<Vec<Symbol<'id>>> {
        let v = match self {
            Self::Real(v) => v,
            Self::Int(vt) => vt.term(),
            Self::Bool(_) => return Some(Vec::new()),
        };
        let mut symbols = Vec::new();
        for (dim, _) in v.iter().filter(|(dim, _)| *dim != CONST_DIM) {
            match term_of_dim(ctx, dim) {
                Some(t) if ctx.is_closed(t) => symbols.extend(ctx.symbols(t)),
                Some(_) => return None,
                None => symbols.push(sym_of_dim(ctx, dim)?),
            }
        }
        Some(symbols)
    }

    /// Can this move be played for the symbol `x`? Its kind must fit `x`'s
    /// type, and it may only mention numeric symbols of `ctx` (and closed
    /// terms over them, such as floor atoms; see
    /// [`dim_of_term`](crate::linalg::affine::dim_of_term)).
    fn fits<'id>(&self, ctx: &Context<'id>, x: Symbol<'id>) -> bool {
        let Some(symbols) = self.symbols(ctx) else {
            return false;
        };
        let numeric = symbols
            .iter()
            .all(|s| matches!(ctx.typ_symbol(*s), Typ::Int | Typ::Real));
        match (self, ctx.typ_symbol(x)) {
            (Self::Real(_), Typ::Real) | (Self::Int(_), Typ::Int) => numeric,
            (Self::Bool(_), Typ::Bool) => true,
            _ => false,
        }
    }

    /// This move as an expression of `ctx`, for a move that [fits](Self::fits).
    fn to_expr<'id>(&self, ctx: &mut Context<'id>) -> Expr<'id> {
        let term = match self {
            Self::Bool(true) => return ctx.mk_true().into(),
            Self::Bool(false) => return ctx.mk_false().into(),
            Self::Real(v) => of_linterm(ctx, v),
            Self::Int(vt) => vt.to_term(ctx),
        };
        // Unreachable: a move that fits mentions only symbols of `ctx`.
        term.unwrap_or_else(|| ctx.mk_real(QQ::zero())).into()
    }
}

/// A strategy skeleton for one player of a [`Game`]: a finite tree of
/// plays, with
/// - at each of the player's own moves, the choices it may make: a set of
///   [`Move`]s at an `Exists`, a set of disjuncts at an `Or`;
/// - at each of the opponent's, every choice: a subtree for each conjunct
///   at an `And`, and at a `Forall` one subtree, in which the opponent's
///   value is a fresh *skolem* symbol.
///
/// Skeletons are written for SAT; a skeleton for UNSAT is one for SAT in
/// the [negated](Game::negate) game.
///
/// The skeleton wins if, whatever values the opponent picks for the
/// skolems, and whichever conjuncts it picks, the player can make choices
/// from the skeleton that reach a true atom: that is, if
/// [`Skeleton::losing_formula`] is unsatisfiable. (A move is a term, so
/// what the player plays at an `Exists` depends on the values chosen
/// above it.)
///
/// Each skeleton node has its own skolem (and, at an `And`, its own
/// fresh Boolean symbols for the encoding of the losing formula). The
/// constructors make them, and skeletons are not `Clone`, so they are never
/// shared between nodes.
///
/// `PartialEq`, `Debug` and dropping work on skeletons of any depth.
pub enum Skeleton<'id> {
    /// The end of a play, at an `Atom`.
    Leaf,
    /// At a `Forall`: the opponent chooses a value.
    Forall(ForallNode<'id>),
    /// At an `Exists`: the player chooses one of finitely many moves.
    Exists(ExistsNode<'id>),
    /// At an `Or`: the player chooses one of some disjuncts.
    Or(OrNode<'id>),
    /// At an `And`: the opponent chooses a conjunct, each of which has a
    /// skeleton.
    And(AndNode<'id>),
}

/// The opponent's choice of a value for `var`, which the skeleton calls
/// `skolem`.
#[derive(Debug, PartialEq, Eq)]
pub struct ForallNode<'id> {
    var: Symbol<'id>,
    skolem: Symbol<'id>,
    next: Box<Skeleton<'id>>,
}

/// The player's choice of a move for `var`.
#[derive(Debug, PartialEq, Eq)]
pub struct ExistsNode<'id> {
    var: Symbol<'id>,
    /// Distinct moves, in the order they were added.
    moves: Vec<(Move, Skeleton<'id>)>,
}

/// The player's choice of a disjunct.
#[derive(Debug, PartialEq, Eq)]
pub struct OrNode<'id> {
    /// Indices of disjuncts.
    choices: BTreeMap<usize, Skeleton<'id>>,
}

/// The opponent's choice of a conjunct.
#[derive(Debug, PartialEq, Eq)]
pub struct AndNode<'id> {
    /// For each conjunct, a Boolean symbol that the losing formula uses for
    /// "the player wins the conjunct", and the conjunct's skeleton.
    conjuncts: Vec<(Symbol<'id>, Skeleton<'id>)>,
}

impl Drop for Skeleton<'_> {
    /// Drops the subtrees iteratively, so that a deep skeleton cannot
    /// overflow the stack.
    fn drop(&mut self) {
        let mut pending = Vec::new();
        self.take_children(&mut pending);
        while let Some(mut skeleton) = pending.pop() {
            skeleton.take_children(&mut pending);
        }
    }
}

impl PartialEq for Skeleton<'_> {
    fn eq(&self, other: &Self) -> bool {
        crate::stack::grow(|| match (self, other) {
            (Self::Leaf, Self::Leaf) => true,
            (Self::Forall(a), Self::Forall(b)) => a == b,
            (Self::Exists(a), Self::Exists(b)) => a == b,
            (Self::Or(a), Self::Or(b)) => a == b,
            (Self::And(a), Self::And(b)) => a == b,
            _ => false,
        })
    }
}

impl Eq for Skeleton<'_> {}

impl std::fmt::Debug for Skeleton<'_> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        crate::stack::grow(|| match self {
            Self::Leaf => f.write_str("Leaf"),
            Self::Forall(n) => f.debug_tuple("Forall").field(n).finish(),
            Self::Exists(n) => f.debug_tuple("Exists").field(n).finish(),
            Self::Or(n) => f.debug_tuple("Or").field(n).finish(),
            Self::And(n) => f.debug_tuple("And").field(n).finish(),
        })
    }
}

/// A skeleton's root node, owned: since [`Skeleton`] implements `Drop`,
/// code that takes a skeleton apart by value matches on this instead (see
/// [`Skeleton::into_parts`]).
enum Parts<'id> {
    Leaf,
    Forall(ForallNode<'id>),
    Exists(ExistsNode<'id>),
    Or(OrNode<'id>),
    And(AndNode<'id>),
}

impl<'id> From<Parts<'id>> for Skeleton<'id> {
    fn from(parts: Parts<'id>) -> Self {
        match parts {
            Parts::Leaf => Self::Leaf,
            Parts::Forall(n) => Self::Forall(n),
            Parts::Exists(n) => Self::Exists(n),
            Parts::Or(n) => Self::Or(n),
            Parts::And(n) => Self::And(n),
        }
    }
}

impl<'id> Skeleton<'id> {
    /// The root node of `self`, moved out.
    fn into_parts(mut self) -> Parts<'id> {
        match &mut self {
            Self::Leaf => Parts::Leaf,
            Self::Forall(n) => Parts::Forall(ForallNode {
                var: n.var,
                skolem: n.skolem,
                next: std::mem::replace(&mut n.next, Box::new(Self::Leaf)),
            }),
            Self::Exists(n) => Parts::Exists(ExistsNode {
                var: n.var,
                moves: std::mem::take(&mut n.moves),
            }),
            Self::Or(n) => Parts::Or(OrNode {
                choices: std::mem::take(&mut n.choices),
            }),
            Self::And(n) => Parts::And(AndNode {
                conjuncts: std::mem::take(&mut n.conjuncts),
            }),
        }
    }

    /// Move the subtrees of `self` to `pending`, leaving them empty, so
    /// that dropping `self` does not recurse.
    fn take_children(&mut self, pending: &mut Vec<Self>) {
        match self {
            Self::Leaf => {}
            Self::Forall(n) => pending.push(std::mem::replace(&mut *n.next, Self::Leaf)),
            Self::Exists(n) => pending.extend(n.moves.drain(..).map(|(_, s)| s)),
            Self::Or(n) => pending.extend(std::mem::take(&mut n.choices).into_values()),
            Self::And(n) => pending.extend(n.conjuncts.drain(..).map(|(_, s)| s)),
        }
    }
}

impl<'id> ForallNode<'id> {
    /// The symbol the opponent chooses a value for.
    #[must_use]
    pub fn var(&self) -> Symbol<'id> {
        self.var
    }

    /// The symbol that stands for the opponent's choice.
    #[must_use]
    pub fn skolem(&self) -> Symbol<'id> {
        self.skolem
    }

    /// The rest of the skeleton, after the opponent's choice.
    #[must_use]
    pub fn next(&self) -> &Skeleton<'id> {
        &self.next
    }
}

impl<'id> ExistsNode<'id> {
    /// The symbol the player chooses a value for.
    #[must_use]
    pub fn var(&self) -> Symbol<'id> {
        self.var
    }

    /// The moves, each with the rest of the skeleton after it.
    pub fn moves(&self) -> impl Iterator<Item = (&Move, &Skeleton<'id>)> + '_ {
        self.moves.iter().map(|(m, s)| (m, s))
    }
}

impl<'id> OrNode<'id> {
    /// The skeleton for disjunct `index`, if the player may choose it.
    #[must_use]
    pub fn get(&self, index: usize) -> Option<&Skeleton<'id>> {
        self.choices.get(&index)
    }

    /// The disjuncts the player may choose (by index), each with its
    /// skeleton, in increasing order.
    pub fn choices(&self) -> impl Iterator<Item = (usize, &Skeleton<'id>)> + '_ {
        self.choices.iter().map(|(i, s)| (*i, s))
    }
}

impl<'id> AndNode<'id> {
    /// For each conjunct, the Boolean symbol that the losing formula uses
    /// for "the player wins the conjunct" (so a model of the losing formula
    /// tells which conjuncts it loses), and the conjunct's skeleton.
    pub fn conjuncts(&self) -> impl Iterator<Item = (Symbol<'id>, &Skeleton<'id>)> + '_ {
        self.conjuncts.iter().map(|(flag, s)| (*flag, s))
    }
}

impl<'id> Skeleton<'id> {
    /// The skeleton that lets the opponent choose a value for `var`, then
    /// continues as `next`.
    pub fn forall(ctx: &mut Context<'id>, var: Symbol<'id>, next: Self) -> Self {
        let name = ctx.show_symbol(var).to_string();
        let typ = ctx.typ_symbol(var).clone();
        let skolem = ctx.mk_symbol(&name, typ);
        Self::Forall(ForallNode {
            var,
            skolem,
            next: Box::new(next),
        })
    }

    /// The skeleton that plays `mv` for `var`, then continues as `next`.
    #[must_use]
    pub fn exists(var: Symbol<'id>, mv: Move, next: Self) -> Self {
        Self::Exists(ExistsNode {
            var,
            moves: vec![(mv, next)],
        })
    }

    /// The skeleton that chooses disjunct `index`, then continues as
    /// `next`.
    #[must_use]
    pub fn or(index: usize, next: Self) -> Self {
        Self::Or(OrNode {
            choices: BTreeMap::from([(index, next)]),
        })
    }

    /// The skeleton that plays each conjunct with the corresponding
    /// skeleton of `conjuncts`.
    pub fn and(ctx: &mut Context<'id>, conjuncts: Vec<Self>) -> Self {
        let conjuncts = conjuncts
            .into_iter()
            .map(|s| (ctx.mk_symbol("won", Typ::Bool), s))
            .collect();
        Self::And(AndNode { conjuncts })
    }

    /// A skeleton for `game` with one choice at each of the player's moves:
    /// [`Move::zero`] at an `Exists`, the first disjunct at an `Or`.
    ///
    /// # Errors
    ///
    /// Returns [`GameError::IllFormed`] if the game is not well-formed (see
    /// [`Game::check`]), and [`GameError::Unsupported`] if the player
    /// quantifies over arrays.
    pub fn simple(ctx: &mut Context<'id>, game: &Game<'id>) -> Result<Self, GameError> {
        game.check(ctx)?;
        simple(ctx, game)
    }

    /// The number of plays: of leaves.
    #[must_use]
    pub fn plays(&self) -> usize {
        crate::stack::grow(|| match self {
            Self::Leaf => 1,
            Self::Forall(n) => n.next.plays(),
            Self::Exists(n) => n.moves.iter().map(|(_, s)| s.plays()).sum(),
            Self::Or(n) => n.choices.values().map(Self::plays).sum(),
            Self::And(n) => n.conjuncts.iter().map(|(_, s)| s.plays()).sum(),
        })
    }

    /// Check that this skeleton is a skeleton for `game`: `game` is
    /// well-formed (see [`Game::check`]); the skeleton follows its shape,
    /// with the same symbols at `Forall` and `Exists`, a skeleton for each
    /// conjunct at an `And`, and the indices of disjuncts at an `Or`; and
    /// each move fits its symbol's type (see [`Move`]) and mentions only
    /// symbols bound above it or the game's parameters. The skeleton's own
    /// symbols (skolems) must not occur in `game`.
    ///
    /// # Errors
    ///
    /// Returns [`GameError::IllFormed`] if `game` is not well-formed,
    /// [`GameError::Mismatch`] if the skeleton does not follow its shape or
    /// one of the skeleton's own symbols occurs in it,
    /// [`GameError::BadMove`] if a move does not fit its symbol's type, and
    /// [`GameError::OutOfScope`] if a move mentions a symbol of the game
    /// that is not bound above it.
    pub fn check(&self, ctx: &Context<'id>, game: &Game<'id>) -> Result<(), GameError> {
        game.check(ctx)?;
        let checker = Checker {
            ctx,
            bound: game.bound(),
            game_symbols: game.symbols(ctx),
        };
        checker.check(game, self, &mut Vec::new())
    }

    /// A formula over the skolems and the game's parameters (and fresh
    /// Boolean symbols) that is satisfiable exactly when the skeleton does
    /// not win `game`: its models give the opponent's choices of values in
    /// a play the skeleton loses. More precisely, for each assignment to the
    /// skolems and parameters, the formula is satisfiable (by some values of
    /// the Booleans) exactly when, with the opponent playing those values,
    /// the skeleton does not win.
    ///
    /// # Errors
    ///
    /// As [`Skeleton::check`], unless this is a skeleton for `game`.
    pub fn losing_formula(
        &self,
        ctx: &mut Context<'id>,
        game: &Game<'id>,
    ) -> Result<Formula<'id>, GameError> {
        self.check(ctx, game)?;
        let mut encoder = Encoder {
            ctx,
            conditions: Vec::new(),
        };
        let wins = encoder.wins(game, self, &SymbolMap::new())?;
        let mut parts: Vec<_> = wins.into_iter().map(|w| encoder.ctx.mk_not(w)).collect();
        parts.append(&mut encoder.conditions);
        Ok(ctx.mk_and(&parts))
    }

    /// Add the plays of `other` to this skeleton, returning formulas that,
    /// conjoined with this skeleton's [losing formula](Self::losing_formula)
    /// from before, give one for the extended skeleton: so the losing
    /// formula can be kept in a solver and extended as the skeleton grows.
    ///
    /// The extended skeleton keeps this skeleton's skolems where the two
    /// share a node.
    ///
    /// # Errors
    ///
    /// As [`Skeleton::check`], unless both are skeletons for `game`; the
    /// skeleton is then unchanged.
    pub fn extend(
        &mut self,
        ctx: &mut Context<'id>,
        game: &Game<'id>,
        other: Self,
    ) -> Result<Vec<Formula<'id>>, GameError> {
        self.check(ctx, game)?;
        other.check(ctx, game)?;
        let mut encoder = Encoder {
            ctx,
            conditions: Vec::new(),
        };
        let wins = encoder.merge(game, self, other, &SymbolMap::new())?;
        let mut parts: Vec<_> = wins.into_iter().map(|w| encoder.ctx.mk_not(w)).collect();
        parts.append(&mut encoder.conditions);
        Ok(parts)
    }
}

/// [`Skeleton::simple`], for a well-formed game.
///
/// # Errors
///
/// Returns [`GameError::Unsupported`] if the player quantifies over arrays.
pub(super) fn simple<'id>(
    ctx: &mut Context<'id>,
    game: &Game<'id>,
) -> Result<Skeleton<'id>, GameError> {
    crate::stack::grow(|| {
        Ok(match game {
            Game::Atom(_) => Skeleton::Leaf,
            Game::Forall(x, g) => {
                let next = simple(ctx, g)?;
                Skeleton::forall(ctx, *x, next)
            }
            Game::Exists(x, g) => {
                let mv = Move::zero(ctx.typ_symbol(*x)).ok_or_else(|| GameError::Unsupported {
                    symbol: ctx.show_symbol(*x).to_string(),
                })?;
                Skeleton::exists(*x, mv, simple(ctx, g)?)
            }
            Game::Or(gs) => {
                let first = gs
                    .first()
                    .ok_or_else(|| GameError::IllFormed("an empty junction".to_string()))?;
                Skeleton::or(0, simple(ctx, first)?)
            }
            Game::And(gs) => {
                let conjuncts = gs
                    .iter()
                    .map(|g| simple(ctx, g))
                    .collect::<Result<_, _>>()?;
                Skeleton::and(ctx, conjuncts)
            }
        })
    })
}

impl<'id> Skeleton<'id> {
    /// Add the plays of `other`, a skeleton for the same game, keeping this
    /// skeleton's symbols where the two share a node: [`Skeleton::extend`]
    /// without the checks and the losing formula. (Parts of `other` that do
    /// not match are dropped.)
    pub(super) fn union(&mut self, other: Self) {
        crate::stack::grow(|| match (self, other.into_parts()) {
            (Self::Forall(mine), Parts::Forall(theirs)) => mine.next.union(*theirs.next),
            (Self::Exists(mine), Parts::Exists(theirs)) => {
                for (mv, sub) in theirs.moves {
                    match mine.moves.iter_mut().find(|(m, _)| *m == mv) {
                        Some((_, old)) => old.union(sub),
                        None => mine.moves.push((mv, sub)),
                    }
                }
            }
            (Self::Or(mine), Parts::Or(theirs)) => {
                for (i, sub) in theirs.choices {
                    match mine.choices.get_mut(&i) {
                        Some(old) => old.union(sub),
                        None => {
                            mine.choices.insert(i, sub);
                        }
                    }
                }
            }
            (Self::And(mine), Parts::And(theirs)) => {
                for ((_, old), (_, sub)) in mine.conjuncts.iter_mut().zip(theirs.conjuncts) {
                    old.union(sub);
                }
            }
            _ => {}
        })
    }
}

/// A choice at a node with a single one: a move at an `Exists`, or a
/// disjunct at an `Or`. Seen from the opponent's skeleton, the same choice
/// leads past a `Forall` (of the move's symbol), or into a conjunct.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(super) enum Choice<'id> {
    Move(Symbol<'id>, Move),
    Disjunct(usize),
}

impl<'id> Skeleton<'id> {
    /// Split off the longest prefix of `Exists` and `Or` nodes that have a
    /// single choice each, returning the choices and what follows them.
    pub(super) fn into_prefix(self) -> (Vec<Choice<'id>>, Self) {
        let mut prefix = Vec::new();
        let mut skel = self;
        loop {
            skel = match skel.into_parts() {
                Parts::Exists(mut n) => match n.moves.pop() {
                    Some((mv, next)) if n.moves.is_empty() => {
                        prefix.push(Choice::Move(n.var, mv));
                        next
                    }
                    popped => {
                        n.moves.extend(popped);
                        return (prefix, Self::Exists(n));
                    }
                },
                Parts::Or(mut n) => match n.choices.pop_first() {
                    Some((i, next)) if n.choices.is_empty() => {
                        prefix.push(Choice::Disjunct(i));
                        next
                    }
                    popped => {
                        n.choices.extend(popped);
                        return (prefix, Self::Or(n));
                    }
                },
                other => return (prefix, other.into()),
            }
        }
    }

    /// `inner`, after the single choices of `prefix`: the inverse of
    /// [`Skeleton::into_prefix`].
    pub(super) fn with_prefix(prefix: Vec<Choice<'id>>, inner: Self) -> Self {
        prefix
            .into_iter()
            .rev()
            .fold(inner, |next, choice| match choice {
                Choice::Move(x, mv) => Self::exists(x, mv, next),
                Choice::Disjunct(i) => Self::or(i, next),
            })
    }

    /// [`Skeleton::extend`] at the end of `path`, the opponent's choices
    /// from the root of `game`: add the plays of `other`, a skeleton for
    /// the subgame there, to this skeleton's (unique) node there, which
    /// `path` reaches past `Forall`s and into conjuncts. Returns formulas
    /// as [`Skeleton::extend`] does.
    ///
    /// # Errors
    ///
    /// As [`Skeleton::check`] (with [`GameError::Mismatch`] for a bad
    /// path), unless this is a skeleton for `game`, `path` leads through
    /// its `Forall` and `And` nodes, and `other` is a skeleton for the
    /// subgame there; the skeleton is then unchanged.
    pub(super) fn extend_at(
        &mut self,
        ctx: &mut Context<'id>,
        game: &Game<'id>,
        path: &[Choice<'id>],
        other: Self,
    ) -> Result<Vec<Formula<'id>>, GameError> {
        self.check(ctx, game)?;
        let sub = path
            .iter()
            .try_fold(game, |g, choice| g.child(choice))
            .ok_or_else(|| mismatch("a path out of the game"))?;
        other.check(ctx, sub)?;
        let mut encoder = Encoder {
            ctx,
            conditions: Vec::new(),
        };
        let wins = encoder.graft(game, self, path, other, &SymbolMap::new())?;
        let mut parts: Vec<_> = wins.into_iter().map(|w| encoder.ctx.mk_not(w)).collect();
        parts.append(&mut encoder.conditions);
        Ok(parts)
    }
}

fn mismatch(what: &str) -> GameError {
    GameError::Mismatch(what.to_string())
}

struct Checker<'a, 'id> {
    ctx: &'a Context<'id>,
    /// The symbols the game binds.
    bound: SymbolSet<'id>,
    game_symbols: SymbolSet<'id>,
}

impl<'id> Checker<'_, 'id> {
    /// Check `skel` against `game`, under the binders `scope`.
    fn check(
        &self,
        game: &Game<'id>,
        skel: &Skeleton<'id>,
        scope: &mut Vec<Symbol<'id>>,
    ) -> Result<(), GameError> {
        crate::stack::grow(|| match (game, skel) {
            (Game::Atom(_), Skeleton::Leaf) => Ok(()),
            (Game::Forall(x, g), Skeleton::Forall(n)) => {
                if n.var != *x {
                    return Err(mismatch("a Forall of another symbol"));
                }
                self.fresh(n.skolem)?;
                scope.push(*x);
                let result = self.check(g, &n.next, scope);
                scope.pop();
                result
            }
            (Game::Exists(x, g), Skeleton::Exists(n)) => {
                if n.var != *x {
                    return Err(mismatch("an Exists of another symbol"));
                }
                for (mv, sub) in &n.moves {
                    self.check_move(*x, mv, scope)?;
                    scope.push(*x);
                    let result = self.check(g, sub, scope);
                    scope.pop();
                    result?;
                }
                Ok(())
            }
            (Game::Or(gs), Skeleton::Or(n)) => n.choices.iter().try_for_each(|(i, sub)| {
                let g = gs
                    .get(*i)
                    .ok_or_else(|| mismatch("a disjunct out of range"))?;
                self.check(g, sub, scope)
            }),
            (Game::And(gs), Skeleton::And(n)) => {
                if gs.len() != n.conjuncts.len() {
                    return Err(mismatch("a different number of conjuncts"));
                }
                gs.iter()
                    .zip(&n.conjuncts)
                    .try_for_each(|(g, (flag, sub))| {
                        self.fresh(*flag)?;
                        self.check(g, sub, scope)
                    })
            }
            _ => Err(mismatch("a node of another kind")),
        })
    }

    /// Check that the skeleton's own symbol `s` does not occur in the game.
    fn fresh(&self, s: Symbol<'id>) -> Result<(), GameError> {
        if self.game_symbols.contains(&s) {
            return Err(GameError::Mismatch(format!(
                "the skeleton's symbol {} occurs in the game",
                self.ctx.show_symbol(s)
            )));
        }
        Ok(())
    }

    fn check_move(
        &self,
        x: Symbol<'id>,
        mv: &Move,
        scope: &[Symbol<'id>],
    ) -> Result<(), GameError> {
        let symbol = || self.ctx.show_symbol(x).to_string();
        if !mv.fits(self.ctx, x) {
            return Err(GameError::BadMove { symbol: symbol() });
        }
        for s in mv.symbols(self.ctx).unwrap_or_default() {
            if self.bound.contains(&s) && !scope.contains(&s) {
                return Err(GameError::OutOfScope {
                    symbol: symbol(),
                    mentions: self.ctx.show_symbol(s).to_string(),
                });
            }
        }
        Ok(())
    }
}

/// Builds losing formulas.
struct Encoder<'a, 'id> {
    ctx: &'a mut Context<'id>,
    /// Conditions `w => won` for the Boolean `won` of a conjunct and each
    /// formula `w` of its [`Encoder::wins`].
    conditions: Vec<Formula<'id>>,
}

impl<'id> Encoder<'_, 'id> {
    /// Formulas whose disjunction, given [`Encoder::conditions`], says that
    /// `skel` wins `game` when the game's bound symbols have the values
    /// `values` gives (over skolems and parameters): one for each play to
    /// an atom, or to an `And`, where the play continues in the conjuncts.
    fn wins(
        &mut self,
        game: &Game<'id>,
        skel: &Skeleton<'id>,
        values: &SymbolMap<'id, Expr<'id>>,
    ) -> Result<Vec<Formula<'id>>, GameError> {
        crate::stack::grow(|| {
            Ok(match (game, skel) {
                (Game::Atom(f), Skeleton::Leaf) => vec![self.substitute(values, *f)],
                (Game::Forall(x, g), Skeleton::Forall(n)) => {
                    let values = self.with_skolem(values, *x, n.skolem);
                    self.wins(g, &n.next, &values)?
                }
                (Game::Exists(x, g), Skeleton::Exists(n)) => {
                    let mut wins = Vec::new();
                    for (mv, sub) in &n.moves {
                        let values = self.with_move(values, *x, mv);
                        wins.append(&mut self.wins(g, sub, &values)?);
                    }
                    wins
                }
                (Game::Or(gs), Skeleton::Or(n)) => {
                    let mut wins = Vec::new();
                    for (i, sub) in &n.choices {
                        let g = gs
                            .get(*i)
                            .ok_or_else(|| mismatch("a disjunct out of range"))?;
                        wins.append(&mut self.wins(g, sub, values)?);
                    }
                    wins
                }
                (Game::And(gs), Skeleton::And(n)) => {
                    let mut won = Vec::with_capacity(n.conjuncts.len());
                    for (g, (flag, sub)) in gs.iter().zip(&n.conjuncts) {
                        let flag = self.flag(*flag);
                        for w in self.wins(g, sub, values)? {
                            let condition = self.ctx.mk_if(w, flag);
                            self.conditions.push(condition);
                        }
                        won.push(flag);
                    }
                    vec![self.ctx.mk_and(&won)]
                }
                _ => return Err(mismatch("a node of another kind")),
            })
        })
    }

    /// Merge `theirs` into `mine` (both skeletons for `game`), returning
    /// the [`Encoder::wins`] of the plays that are new, except under an
    /// `And` that `mine` already has, whose new plays go into
    /// [`Encoder::conditions`].
    fn merge(
        &mut self,
        game: &Game<'id>,
        mine: &mut Skeleton<'id>,
        theirs: Skeleton<'id>,
        values: &SymbolMap<'id, Expr<'id>>,
    ) -> Result<Vec<Formula<'id>>, GameError> {
        crate::stack::grow(|| {
            Ok(match (game, mine, theirs.into_parts()) {
                (Game::Atom(_), Skeleton::Leaf, Parts::Leaf) => Vec::new(),
                (Game::Forall(x, g), Skeleton::Forall(mine), Parts::Forall(theirs)) => {
                    let values = self.with_skolem(values, *x, mine.skolem);
                    self.merge(g, &mut mine.next, *theirs.next, &values)?
                }
                (Game::Exists(x, g), Skeleton::Exists(mine), Parts::Exists(theirs)) => {
                    let mut wins = Vec::new();
                    for (mv, sub) in theirs.moves {
                        let values = self.with_move(values, *x, &mv);
                        match mine.moves.iter_mut().find(|(m, _)| *m == mv) {
                            Some((_, old)) => wins.append(&mut self.merge(g, old, sub, &values)?),
                            None => {
                                wins.append(&mut self.wins(g, &sub, &values)?);
                                mine.moves.push((mv, sub));
                            }
                        }
                    }
                    wins
                }
                (Game::Or(gs), Skeleton::Or(mine), Parts::Or(theirs)) => {
                    let mut wins = Vec::new();
                    for (i, sub) in theirs.choices {
                        let g = gs
                            .get(i)
                            .ok_or_else(|| mismatch("a disjunct out of range"))?;
                        match mine.choices.get_mut(&i) {
                            Some(old) => wins.append(&mut self.merge(g, old, sub, values)?),
                            None => {
                                wins.append(&mut self.wins(g, &sub, values)?);
                                mine.choices.insert(i, sub);
                            }
                        }
                    }
                    wins
                }
                (Game::And(gs), Skeleton::And(mine), Parts::And(theirs)) => {
                    for ((g, (flag, old)), (_, sub)) in
                        gs.iter().zip(&mut mine.conjuncts).zip(theirs.conjuncts)
                    {
                        let flag = self.flag(*flag);
                        for w in self.merge(g, old, sub, values)? {
                            let condition = self.ctx.mk_if(w, flag);
                            self.conditions.push(condition);
                        }
                    }
                    Vec::new()
                }
                _ => return Err(mismatch("a node of another kind")),
            })
        })
    }

    /// [`Encoder::merge`] at the end of `path` (see
    /// [`Skeleton::extend_at`]).
    fn graft(
        &mut self,
        game: &Game<'id>,
        mine: &mut Skeleton<'id>,
        path: &[Choice<'id>],
        theirs: Skeleton<'id>,
        values: &SymbolMap<'id, Expr<'id>>,
    ) -> Result<Vec<Formula<'id>>, GameError> {
        crate::stack::grow(|| {
            let Some((choice, rest)) = path.split_first() else {
                return self.merge(game, mine, theirs, values);
            };
            Ok(match (choice, game, mine) {
                (Choice::Move(y, _), Game::Forall(x, g), Skeleton::Forall(n)) if x == y => {
                    let values = self.with_skolem(values, *x, n.skolem);
                    self.graft(g, &mut n.next, rest, theirs, &values)?
                }
                (Choice::Disjunct(i), Game::And(gs), Skeleton::And(n)) => {
                    let (g, (flag, sub)) = gs
                        .get(*i)
                        .zip(n.conjuncts.get_mut(*i))
                        .ok_or_else(|| mismatch("a conjunct out of range"))?;
                    let flag = self.flag(*flag);
                    for w in self.graft(g, sub, rest, theirs, values)? {
                        let condition = self.ctx.mk_if(w, flag);
                        self.conditions.push(condition);
                    }
                    Vec::new()
                }
                _ => return Err(mismatch("a path of another shape")),
            })
        })
    }

    fn flag(&mut self, flag: Symbol<'id>) -> Formula<'id> {
        match self.ctx.mk_const(flag) {
            Ok(Expr::Formula(f)) => f,
            // Unreachable: flags are Boolean constants.
            _ => self.ctx.mk_false(),
        }
    }

    fn with_skolem(
        &mut self,
        values: &SymbolMap<'id, Expr<'id>>,
        x: Symbol<'id>,
        skolem: Symbol<'id>,
    ) -> SymbolMap<'id, Expr<'id>> {
        #[expect(clippy::expect_used, reason = "skolems are first-order constants")]
        let skolem = self.ctx.mk_const(skolem).expect("a constant");
        let mut values = values.clone();
        values.insert(x, skolem);
        values
    }

    fn with_move(
        &mut self,
        values: &SymbolMap<'id, Expr<'id>>,
        x: Symbol<'id>,
        mv: &Move,
    ) -> SymbolMap<'id, Expr<'id>> {
        let term = mv.to_expr(self.ctx);
        // The move is over the symbols above it, which take their values.
        #[expect(
            clippy::expect_used,
            reason = "values have their symbols' types, and moves are closed"
        )]
        let value = crate::syntax::substitute_map(self.ctx, values, term).expect("well-typed");
        let mut values = values.clone();
        values.insert(x, value);
        values
    }

    fn substitute(&mut self, values: &SymbolMap<'id, Expr<'id>>, f: Formula<'id>) -> Formula<'id> {
        match crate::syntax::substitute_map(self.ctx, values, f.into()) {
            Ok(Expr::Formula(f)) => f,
            // Unreachable: values have their symbols' types, atoms are
            // closed, and substitution preserves sorts.
            _ => f,
        }
    }
}
