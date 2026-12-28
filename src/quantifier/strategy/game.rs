//! Formulas as games: the normal form strategy improvement works on.

use super::skeleton::Choice;
use super::GameError;
use crate::syntax::transform::lift_quantifiers;
use crate::syntax::traverse::Quantified;
use crate::syntax::{
    substitute, substitute_map, Context, Expr, Formula, FormulaView, Quantifier, Symbol, SymbolMap,
    SymbolSet, Typ, TypFo,
};

/// A closed formula as a game between two players, SAT and UNSAT, in which
/// SAT has a winning strategy exactly when the formula is true.
///
/// SAT moves at `Exists` (choosing a value for the symbol) and `Or`
/// (choosing a disjunct); UNSAT moves at `Forall` and `And`. A play ends at
/// an `Atom`, which SAT wins if the formula holds for the values chosen.
/// Quantified variables are symbols, bound by the `Forall` or `Exists`
/// above them; symbols that are not bound anywhere in the game are its
/// parameters, whose values are fixed before play starts.
///
/// [`Game::normalize`] builds the game of a formula; [`Game::check`] states
/// what a game built by hand must satisfy.
///
/// `Clone`, `PartialEq`, `Debug` and dropping work on games of any depth.
pub enum Game<'id> {
    /// The end of a play: a closed, quantifier-free formula.
    Atom(Formula<'id>),
    /// UNSAT chooses a conjunct.
    And(Vec<Game<'id>>),
    /// SAT chooses a disjunct.
    Or(Vec<Game<'id>>),
    /// UNSAT chooses a value for the symbol.
    Forall(Symbol<'id>, Box<Game<'id>>),
    /// SAT chooses a value for the symbol.
    Exists(Symbol<'id>, Box<Game<'id>>),
}

impl Drop for Game<'_> {
    /// Drops the subgames iteratively, so that a deep game cannot overflow
    /// the stack.
    fn drop(&mut self) {
        let mut pending = Vec::new();
        self.take_children(&mut pending);
        while let Some(mut game) = pending.pop() {
            game.take_children(&mut pending);
        }
    }
}

impl Clone for Game<'_> {
    fn clone(&self) -> Self {
        crate::stack::grow(|| match self {
            Self::Atom(f) => Self::Atom(*f),
            Self::And(gs) => Self::And(gs.clone()),
            Self::Or(gs) => Self::Or(gs.clone()),
            Self::Forall(x, g) => Self::Forall(*x, g.clone()),
            Self::Exists(x, g) => Self::Exists(*x, g.clone()),
        })
    }
}

impl PartialEq for Game<'_> {
    fn eq(&self, other: &Self) -> bool {
        crate::stack::grow(|| match (self, other) {
            (Self::Atom(f), Self::Atom(g)) => f == g,
            (Self::And(gs), Self::And(hs)) | (Self::Or(gs), Self::Or(hs)) => gs == hs,
            (Self::Forall(x, g), Self::Forall(y, h)) | (Self::Exists(x, g), Self::Exists(y, h)) => {
                x == y && g == h
            }
            _ => false,
        })
    }
}

impl Eq for Game<'_> {}

impl std::fmt::Debug for Game<'_> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        crate::stack::grow(|| match self {
            Self::Atom(a) => f.debug_tuple("Atom").field(a).finish(),
            Self::And(gs) => f.debug_tuple("And").field(gs).finish(),
            Self::Or(gs) => f.debug_tuple("Or").field(gs).finish(),
            Self::Forall(x, g) => f.debug_tuple("Forall").field(x).field(g).finish(),
            Self::Exists(x, g) => f.debug_tuple("Exists").field(x).field(g).finish(),
        })
    }
}

impl<'id> Game<'id> {
    /// Move the subgames of `self` to `pending`, leaving childless
    /// placeholders, so that dropping `self` does not recurse.
    fn take_children(&mut self, pending: &mut Vec<Self>) {
        match self {
            Self::Atom(_) => {}
            Self::And(gs) | Self::Or(gs) => pending.append(gs),
            Self::Forall(_, g) | Self::Exists(_, g) => {
                pending.push(std::mem::replace(&mut **g, Self::And(Vec::new())));
            }
        }
    }

    /// The game of the closed formula `formula`: its quantifiers, and the
    /// `&&` and `||` above them, as moves, with negations pushed to the
    /// atoms. Each quantifier's variable becomes a fresh symbol (so each
    /// is bound once). Maximal quantifier-free subformulas become atoms, and
    /// the quantifier-free conjuncts (or disjuncts) of a junction that has
    /// quantified ones are grouped into one atom. Leading negations of an
    /// atom cancel in pairs, so it has at most one.
    ///
    /// Quantifiers are first lifted out of terms and `ite` conditions (see
    /// [`prenex`](crate::syntax::transform::prenex)), and an `ite` with a
    /// quantified branch is played as `(c && t) || (!c && e)`. A shared
    /// quantified subformula becomes one subgame per occurrence, so the game
    /// can be much larger than the formula's DAG.
    ///
    /// The game's value (whether SAT has a winning strategy) is the
    /// formula's truth value, and [`Game::to_formula`] gives back a formula
    /// equivalent to it.
    ///
    /// # Errors
    ///
    /// Returns [`GameError::NotClosed`] if `formula` has free variables.
    pub fn normalize(ctx: &mut Context<'id>, formula: Formula<'id>) -> Result<Self, GameError> {
        if !ctx.is_closed(formula) {
            return Err(GameError::NotClosed);
        }
        let lifted = lift_quantifiers(ctx, formula);
        let mut normalizer = Normalizer {
            ctx,
            quantified: Quantified::default(),
            env: Vec::new(),
        };
        Ok(normalizer.game(lifted, true))
    }

    /// The game of the negated formula: the players swap roles, and each
    /// atom is negated (an atom `!f` becomes `f`, so negating twice gives
    /// back the same game if no atom starts with `!!`, as in the games
    /// [`Game::normalize`] builds). SAT wins it exactly when UNSAT wins this
    /// game.
    #[must_use]
    pub fn negate(&self, ctx: &mut Context<'id>) -> Self {
        crate::stack::grow(|| match self {
            Self::Atom(f) => Self::Atom(match ctx.view_formula(*f) {
                FormulaView::Not(g) => g,
                _ => ctx.mk_not(*f),
            }),
            Self::And(gs) => Self::Or(gs.iter().map(|g| g.negate(ctx)).collect()),
            Self::Or(gs) => Self::And(gs.iter().map(|g| g.negate(ctx)).collect()),
            Self::Forall(x, g) => Self::Exists(*x, Box::new(g.negate(ctx))),
            Self::Exists(x, g) => Self::Forall(*x, Box::new(g.negate(ctx))),
        })
    }

    /// The formula this game plays: true exactly when SAT has a winning
    /// strategy (for a game that passes [`Game::check`]).
    ///
    /// # Errors
    ///
    /// Returns [`GameError::IllFormed`] if the game binds a symbol that is
    /// not first-order, or a quantifier cannot be built over its body.
    pub fn to_formula(&self, ctx: &mut Context<'id>) -> Result<Formula<'id>, GameError> {
        crate::stack::grow(|| {
            Ok(match self {
                Self::Atom(f) => *f,
                Self::And(gs) => {
                    let fs = gs
                        .iter()
                        .map(|g| g.to_formula(ctx))
                        .collect::<Result<Vec<_>, _>>()?;
                    ctx.mk_and(&fs)
                }
                Self::Or(gs) => {
                    let fs = gs
                        .iter()
                        .map(|g| g.to_formula(ctx))
                        .collect::<Result<Vec<_>, _>>()?;
                    ctx.mk_or(&fs)
                }
                Self::Forall(x, g) => {
                    let body = g.to_formula(ctx)?;
                    quantify(ctx, Quantifier::Forall, *x, body)?
                }
                Self::Exists(x, g) => {
                    let body = g.to_formula(ctx)?;
                    quantify(ctx, Quantifier::Exists, *x, body)?
                }
            })
        })
    }

    /// Check that this is a well-formed game: every atom is closed and
    /// quantifier-free, every `And` and `Or` has at least one subgame, and
    /// every bound symbol is first-order (`Int`, `Real`, `Bool` or an
    /// array). A symbol may be bound more than once; an occurrence refers to
    /// the nearest binder above it.
    ///
    /// # Errors
    ///
    /// Returns [`GameError::IllFormed`], describing the first violation
    /// found, if the game is not well-formed.
    pub fn check(&self, ctx: &Context<'id>) -> Result<(), GameError> {
        let mut quantified = Quantified::default();
        let mut stack = vec![self];
        while let Some(game) = stack.pop() {
            match game {
                Self::Atom(f) => {
                    if !ctx.is_closed(*f) || quantified.contains(ctx, f.id) {
                        return Err(GameError::IllFormed(format!(
                            "atom {} is not closed and quantifier-free",
                            ctx.display(*f)
                        )));
                    }
                }
                Self::And(gs) | Self::Or(gs) => {
                    if gs.is_empty() {
                        return Err(GameError::IllFormed("an empty junction".to_string()));
                    }
                    stack.extend(gs);
                }
                Self::Forall(x, g) | Self::Exists(x, g) => {
                    if first_order(ctx, *x).is_none() {
                        return Err(GameError::IllFormed(format!(
                            "{} is bound but not first-order",
                            ctx.show_symbol(*x)
                        )));
                    }
                    stack.push(g);
                }
            }
        }
        Ok(())
    }

    /// The subgame that `choice` leads to from the root: the body of a
    /// quantifier of the choice's symbol, or a junct. `None` if the choice
    /// does not fit.
    pub(super) fn child(&self, choice: &Choice<'id>) -> Option<&Self> {
        match (self, choice) {
            (Self::Forall(x, g) | Self::Exists(x, g), Choice::Move(y, _)) if x == y => Some(g),
            (Self::And(gs) | Self::Or(gs), Choice::Disjunct(i)) => gs.get(*i),
            _ => None,
        }
    }

    /// The symbols this game binds.
    pub(super) fn bound(&self) -> SymbolSet<'id> {
        let mut bound = SymbolSet::new();
        let mut stack = vec![self];
        while let Some(game) = stack.pop() {
            match game {
                Self::Atom(_) => {}
                Self::And(gs) | Self::Or(gs) => stack.extend(gs),
                Self::Forall(x, g) | Self::Exists(x, g) => {
                    bound.insert(*x);
                    stack.push(g);
                }
            }
        }
        bound
    }

    /// Every symbol of this game: bound, or in an atom.
    pub(super) fn symbols(&self, ctx: &Context<'id>) -> SymbolSet<'id> {
        crate::stack::grow(|| {
            let mut symbols = SymbolSet::new();
            let mut stack = vec![self];
            while let Some(game) = stack.pop() {
                match game {
                    Self::Atom(f) => symbols.extend(ctx.symbols(*f)),
                    Self::And(gs) | Self::Or(gs) => stack.extend(gs),
                    Self::Forall(x, g) | Self::Exists(x, g) => {
                        symbols.insert(*x);
                        stack.push(g);
                    }
                }
            }
            symbols
        })
    }
}

/// The type of `x`, if it is first-order.
pub(super) fn first_order<'id>(ctx: &Context<'id>, x: Symbol<'id>) -> Option<TypFo> {
    match ctx.typ_symbol(x) {
        Typ::Int => Some(TypFo::Int),
        Typ::Real => Some(TypFo::Real),
        Typ::Bool => Some(TypFo::Bool),
        Typ::Arr => Some(TypFo::Arr),
        Typ::Fun(..) => None,
    }
}

/// `q x. body`, binding the symbol `x` of `body`.
///
/// # Errors
///
/// Returns [`GameError::IllFormed`] if `x` is not first-order, or `body` is
/// not closed.
fn quantify<'id>(
    ctx: &mut Context<'id>,
    q: Quantifier,
    x: Symbol<'id>,
    body: Formula<'id>,
) -> Result<Formula<'id>, GameError> {
    let ill_formed = |ctx: &Context<'id>| {
        GameError::IllFormed(format!(
            "cannot bind {} in {}",
            ctx.show_symbol(x),
            ctx.display(body)
        ))
    };
    let typ = first_order(ctx, x).ok_or_else(|| ill_formed(ctx))?;
    // Each occurrence of `x` becomes the variable the new binder binds
    // (shifted under the binders it is in).
    let var = ctx.mk_var(0, typ);
    let map = SymbolMap::from([(x, var)]);
    let Ok(Expr::Formula(abstracted)) = substitute_map(ctx, &map, body.into()) else {
        return Err(ill_formed(ctx));
    };
    let name = ctx.show_symbol(x).to_string();
    match q {
        Quantifier::Forall => ctx.mk_forall(&name, typ, abstracted),
        Quantifier::Exists => ctx.mk_exists(&name, typ, abstracted),
    }
    .map_err(|_| ill_formed(ctx))
}

/// Builds a [`Game`] from a formula whose quantifiers are only under `&&`,
/// `||`, `!`, quantifiers and `ite` branches.
struct Normalizer<'a, 'id> {
    ctx: &'a mut Context<'id>,
    quantified: Quantified,
    /// The constants standing for the enclosing binders' variables,
    /// innermost last.
    env: Vec<Expr<'id>>,
}

impl<'id> Normalizer<'_, 'id> {
    /// The game of `f` if `positive`, otherwise of `!f`.
    fn game(&mut self, f: Formula<'id>, positive: bool) -> Game<'id> {
        crate::stack::grow(|| {
            if !self.quantified.contains(self.ctx, f.id) {
                return Game::Atom(self.atom(f, positive));
            }
            match self.ctx.view_formula(f) {
                FormulaView::Not(g) => self.game(g, !positive),
                FormulaView::And(fs) => self.junction(&fs, true, positive),
                FormulaView::Or(fs) => self.junction(&fs, false, positive),
                FormulaView::Quantify(q, name, typ, body) => {
                    let x = self.ctx.mk_symbol(&name, Typ::from(typ));
                    #[expect(clippy::expect_used, reason = "a fresh first-order symbol")]
                    let constant = self.ctx.mk_const(x).expect("a constant");
                    self.env.push(constant);
                    let body = Box::new(self.game(body, positive));
                    self.env.pop();
                    if (q == Quantifier::Exists) == positive {
                        Game::Exists(x, body)
                    } else {
                        Game::Forall(x, body)
                    }
                }
                FormulaView::Ite(c, t, e) => {
                    let not_c = self.ctx.mk_not(c);
                    let then_case = self.ctx.mk_and(&[c, t]);
                    let else_case = self.ctx.mk_and(&[not_c, e]);
                    let cases = self.ctx.mk_or(&[then_case, else_case]);
                    self.game(cases, positive)
                }
                // Unreachable: the only formulas with quantifiers left after
                // lifting are those above.
                _ => Game::Atom(self.atom(f, positive)),
            }
        })
    }

    /// The game of the conjunction of `fs` (if `and`, otherwise their
    /// disjunction), negated unless `positive`.
    fn junction(&mut self, fs: &[Formula<'id>], and: bool, positive: bool) -> Game<'id> {
        crate::stack::grow(|| {
            let (quantified, free): (Vec<Formula<'id>>, Vec<Formula<'id>>) = fs
                .iter()
                .partition(|f| self.quantified.contains(self.ctx, f.id));
            let mut games: Vec<_> = quantified
                .into_iter()
                .map(|f| self.game(f, positive))
                .collect();
            if !free.is_empty() {
                let grouped = if and {
                    self.ctx.mk_and(&free)
                } else {
                    self.ctx.mk_or(&free)
                };
                games.insert(0, Game::Atom(self.atom(grouped, positive)));
            }
            if games.len() == 1 {
                if let Some(game) = games.pop() {
                    return game;
                }
            }
            // Negation swaps the junction (De Morgan).
            if and == positive {
                Game::And(games)
            } else {
                Game::Or(games)
            }
        })
    }

    /// The quantifier-free `f` (negated unless `positive`), with each
    /// variable replaced by its binder's constant.
    fn atom(&mut self, f: Formula<'id>, positive: bool) -> Formula<'id> {
        // Leading negations cancel in pairs, so every atom has at most
        // one (which `Game::negate` relies on).
        let (mut f, mut positive) = (f, positive);
        while let FormulaView::Not(g) = self.ctx.view_formula(f) {
            (f, positive) = (g, !positive);
        }
        let f = if positive { f } else { self.ctx.mk_not(f) };
        let env = &self.env;
        let at = |i: u32, _| {
            let j = env.len().checked_sub(i as usize + 1);
            #[expect(clippy::expect_used, reason = "the formula is closed")]
            j.and_then(|j| env.get(j).copied())
                .expect("a bound variable")
        };
        match substitute(self.ctx, &at, f.into()) {
            Ok(Expr::Formula(f)) => f,
            // Unreachable: each constant has its binder's type, and
            // substitution preserves sorts.
            _ => f,
        }
    }
}
