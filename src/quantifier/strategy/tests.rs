//! Properties of games and strategy skeletons.
//!
//! A game is specified by its value: [`play`] decides it by trying every
//! move (with quantifiers over the fixture's finite domains, as the
//! reference evaluator does for formulas), and normalisation must give a
//! game whose value is the formula's truth. A skeleton is specified by
//! [`outcome`], which plays it against given values of its skolems; the
//! losing formula must hold, for some values of its Booleans, exactly when
//! the skeleton loses.

#![expect(clippy::panic, reason = "test-only code; failures should be loud")]

use proptest::prelude::*;

use super::{counter_strategy, Game, GameError, ModelBased, Move, Skeleton};
use crate::linalg::affine::{
    dim_of_sym, dim_of_term, evaluate_affine, of_linterm, sym_of_dim, term_of_dim, CONST_DIM,
};
use crate::linalg::{Dim, QQVector};
use crate::num::{QQ, ZZ};
use crate::quantifier::{IntVirtualTerm, Round};
use crate::syntax::testing::{
    formula, linear_formula, mixed_formula, model, presburger_formula, with_fixture, Domains,
    Fixture, FormulaR, Model, ModelR, TermR, Val,
};
use crate::syntax::{Formula, Symbol, SymbolSet, Typ, TypFo};

fn fail(e: impl std::fmt::Display) -> TestCaseError {
    TestCaseError::fail(e.to_string())
}

/// The first-order type of a symbol of a game.
fn typ_fo<'id>(fx: &Fixture<'id>, x: Symbol<'id>) -> TypFo {
    match fx.ctx.typ_symbol(x) {
        Typ::Int => TypFo::Int,
        Typ::Real => TypFo::Real,
        Typ::Bool => TypFo::Bool,
        t => panic!("games here only bind Int, Real and Bool symbols, not {t:?}"),
    }
}

/// Give `x` the value `v` in `m`.
fn assign<'id>(m: &mut Model<'id>, x: Symbol<'id>, v: &Val) {
    match v {
        Val::Num(q) => m.set_const(x, q.clone()),
        Val::Bool(b) => {
            m.props.retain(|(s, _)| *s != x);
            m.props.push((x, *b));
        }
    }
}

/// The value of `x` in `m`.
fn lookup<'id>(m: &Model<'id>, x: Symbol<'id>) -> Val {
    if let Some((_, q)) = m.consts.iter().find(|(s, _)| *s == x) {
        return Val::Num(q.clone());
    }
    match m.props.iter().find(|(s, _)| *s == x) {
        Some((_, b)) => Val::Bool(*b),
        None => panic!("no value for {x:?}"),
    }
}

/// Does SAT win `game` from `m`, with quantifiers over `fx.domains`?
fn play<'id>(fx: &Fixture<'id>, m: &mut Model<'id>, game: &Game<'id>) -> bool {
    match game {
        Game::Atom(f) => fx.holds(m, *f),
        Game::And(gs) => gs.iter().all(|g| play(fx, m, g)),
        Game::Or(gs) => gs.iter().any(|g| play(fx, m, g)),
        Game::Forall(x, g) | Game::Exists(x, g) => {
            let mut outcomes = fx.domains.values(typ_fo(fx, *x)).into_iter().map(|v| {
                assign(m, *x, &v);
                play(fx, m, g)
            });
            if matches!(game, Game::Forall(..)) {
                outcomes.all(|won| won)
            } else {
                outcomes.any(|won| won)
            }
        }
    }
}

/// The closed formula of a random formula and model.
fn closed<'id>(
    fx: &mut Fixture<'id>,
    phi: &crate::syntax::testing::FormulaR,
    m: &crate::syntax::testing::ModelR,
) -> Formula<'id> {
    let phi = fx.formula(phi);
    fx.at_free_values(m, phi)
}

/// Checks on the shape of a normalised game: well-formed, binding fresh
/// symbols, each once.
fn check_shape<'id>(fx: &Fixture<'id>, game: &Game<'id>) -> Result<(), TestCaseError> {
    game.check(&fx.ctx).map_err(fail)?;
    let fixture: SymbolSet<'id> = fx.all_symbols().into_iter().collect();
    let mut bound = SymbolSet::new();
    let mut stack = vec![game];
    while let Some(g) = stack.pop() {
        match g {
            Game::Atom(_) => {}
            Game::And(gs) | Game::Or(gs) => {
                prop_assert!(gs.len() >= 2, "a junction of {} games", gs.len());
                stack.extend(gs);
            }
            Game::Forall(x, g) | Game::Exists(x, g) => {
                prop_assert!(!fixture.contains(x), "binds a fixture symbol");
                prop_assert!(bound.insert(*x), "binds a symbol twice");
                stack.push(g);
            }
        }
    }
    Ok(())
}

proptest! {
    #![proptest_config(ProptestConfig::with_cases(128))]

    /// A formula's game has the formula's value, and so does the formula
    /// it gives back; its negation has the opposite value.
    #[test]
    fn normalize_preserves_truth(phi in formula(), m in model()) {
        with_fixture(|fx| {
            fx.domains = Domains::Small;
            let phi = closed(fx, &phi, &m);
            let game = Game::normalize(&mut fx.ctx, phi).map_err(fail)?;
            check_shape(fx, &game)?;
            let mut m = fx.model(&m);
            let truth = fx.holds(&m, phi);
            prop_assert_eq!(play(fx, &mut m, &game), truth);
            let back = game.to_formula(&mut fx.ctx).map_err(fail)?;
            prop_assert_eq!(fx.holds(&m, back), truth);
            let negated = game.negate(&mut fx.ctx);
            prop_assert_eq!(play(fx, &mut m, &negated), !truth);
            prop_assert_eq!(&negated.negate(&mut fx.ctx), &game);
            Ok(())
        })?;
    }

    /// Only closed formulas have games.
    #[test]
    fn open_formulas_are_rejected(phi in formula()) {
        with_fixture(|fx| {
            let phi = fx.formula(&phi);
            if !fx.ctx.is_closed(phi) {
                prop_assert_eq!(Game::normalize(&mut fx.ctx, phi), Err(GameError::NotClosed));
            }
            Ok(())
        })?;
    }
}

// ---------------------------------------------------------------------------
// Skeletons
// ---------------------------------------------------------------------------

/// Choices for building random skeletons and values, drawn from a list
/// (and zero once it runs out), so that shrinking simplifies them.
struct Chooser {
    choices: Vec<u8>,
    at: usize,
}

impl Chooser {
    fn new(choices: Vec<u8>) -> Self {
        Self { choices, at: 0 }
    }

    /// A number in `0..n`.
    fn pick(&mut self, n: usize) -> usize {
        let c = self.choices.get(self.at).copied().unwrap_or(0);
        self.at += 1;
        usize::from(c) % n.max(1)
    }

    /// One of `items`, which must not be empty.
    fn one_of<'a, T>(&mut self, items: &'a [T]) -> &'a T {
        match items.get(self.pick(items.len())) {
            Some(item) => item,
            None => panic!("nothing to choose from"),
        }
    }

    /// A small integer.
    fn small(&mut self) -> i64 {
        *self.one_of(&[0, 1, -1, 2, -2])
    }
}

/// A random move for `x`, over the fixture's constants and the symbols in
/// `scope` (bound above it), and floor atoms of the real ones (which
/// projection makes, and which the opponent's projection must define).
fn random_move<'id>(
    fx: &mut Fixture<'id>,
    x: Symbol<'id>,
    scope: &[Symbol<'id>],
    ch: &mut Chooser,
) -> Move {
    let typ = fx.ctx.typ_symbol(x).clone();
    // Symbols bound above are listed three times, as moves over them
    // test the substitution of earlier moves and skolems.
    let candidates: Vec<Symbol<'id>> = fx
        .ints
        .iter()
        .chain(&fx.reals)
        .chain(scope)
        .chain(scope)
        .chain(scope)
        .copied()
        .filter(|s| matches!(fx.ctx.typ_symbol(*s), Typ::Int | Typ::Real))
        .collect();
    let mut term = || {
        let mut v = QQVector::of_term(CONST_DIM, QQ::of_i64(ch.small()));
        for _ in 0..ch.pick(3) {
            let s = *ch.one_of(&candidates);
            let dim = if *fx.ctx.typ_symbol(s) == Typ::Real && ch.pick(2) == 1 {
                // `floor(s + k/2)`.
                let mut u = QQVector::of_term(dim_of_sym(s), QQ::one());
                u.add_term(CONST_DIM, QQ::of_i64(ch.small()) * QQ::of_i64(2).inverse());
                let arg = of_linterm(&mut fx.ctx, &u).unwrap_or_else(|| panic!("a term"));
                dim_of_term(fx.ctx.mk_floor(arg))
            } else {
                dim_of_sym(s)
            };
            v.add_term(dim, QQ::of_i64(ch.small()));
        }
        v
    };
    match typ {
        Typ::Real => Move::Real(term()),
        Typ::Int => {
            let t = term();
            let divisor = QQ::of_i64(1 + ch.small().abs());
            let t = t.scalar_mul(&divisor.inverse());
            let round = if ch.pick(2) == 1 {
                Round::Ceiling
            } else {
                Round::Floor
            };
            Move::Int(IntVirtualTerm::new(t, round, ZZ::of_i64(ch.small())))
        }
        Typ::Bool => Move::Bool(ch.pick(2) == 1),
        t => panic!("no moves for {t:?}"),
    }
}

/// A random skeleton for `game`, with one choice at each of SAT's moves.
fn random_skeleton<'id>(
    fx: &mut Fixture<'id>,
    game: &Game<'id>,
    scope: &mut Vec<Symbol<'id>>,
    ch: &mut Chooser,
) -> Skeleton<'id> {
    match game {
        Game::Atom(_) => Skeleton::Leaf,
        Game::Forall(x, g) => {
            scope.push(*x);
            let next = random_skeleton(fx, g, scope, ch);
            scope.pop();
            Skeleton::forall(&mut fx.ctx, *x, next)
        }
        Game::Exists(x, g) => {
            let mv = random_move(fx, *x, scope, ch);
            scope.push(*x);
            let next = random_skeleton(fx, g, scope, ch);
            scope.pop();
            Skeleton::exists(*x, mv, next)
        }
        Game::Or(gs) => {
            let i = ch.pick(gs.len());
            Skeleton::or(i, random_skeleton(fx, disjunct(gs, i), scope, ch))
        }
        Game::And(gs) => {
            let subs = gs
                .iter()
                .map(|g| random_skeleton(fx, g, scope, ch))
                .collect();
            Skeleton::and(&mut fx.ctx, subs)
        }
    }
}

/// Give each skolem of `skel` a random value in `m`, from the full
/// domains.
fn assign_skolems<'id>(
    fx: &Fixture<'id>,
    m: &mut Model<'id>,
    skel: &Skeleton<'id>,
    ch: &mut Chooser,
) {
    match skel {
        Skeleton::Leaf => {}
        Skeleton::Forall(n) => {
            let values = Domains::Full.values(typ_fo(fx, n.skolem()));
            assign(m, n.skolem(), ch.one_of(&values));
            assign_skolems(fx, m, n.next(), ch);
        }
        Skeleton::Exists(n) => n.moves().for_each(|(_, s)| assign_skolems(fx, m, s, ch)),
        Skeleton::Or(n) => n.choices().for_each(|(_, s)| assign_skolems(fx, m, s, ch)),
        Skeleton::And(n) => n
            .conjuncts()
            .for_each(|(_, s)| assign_skolems(fx, m, s, ch)),
    }
}

fn disjunct<'a, 'id>(gs: &'a [Game<'id>], i: usize) -> &'a Game<'id> {
    gs.get(i).unwrap_or_else(|| panic!("no disjunct {i}"))
}

/// The value of `mv` in `m`.
fn move_value<'id>(fx: &Fixture<'id>, m: &Model<'id>, mv: &Move) -> Val {
    // Floor atoms are terms, evaluated as such.
    let eval = |v: &QQVector| {
        let at = |d: Dim| match (term_of_dim(&fx.ctx, d), sym_of_dim(&fx.ctx, d)) {
            (Some(t), _) => fx.eval_term(m, &mut Vec::new(), t),
            (None, Some(s)) => match lookup(m, s) {
                Val::Num(q) => q,
                Val::Bool(_) => panic!("a Boolean in a move"),
            },
            (None, None) => panic!("{d:?} is no symbol or term"),
        };
        evaluate_affine(at, v)
    };
    match mv {
        Move::Real(v) => Val::Num(eval(v)),
        Move::Int(vt) => {
            let t = eval(vt.term());
            let rounded = match vt.round() {
                Round::Floor => t.floor(),
                Round::Ceiling => -(-t).floor(),
            };
            Val::Num(QQ::of_zz(&(rounded + vt.offset().clone())))
        }
        Move::Bool(b) => Val::Bool(*b),
    }
}

/// Does `skel` win `game` from `m`, where the opponent plays the values of
/// the skolems in `m` and picks any conjunct? Each conjunct's flag gets
/// whether the skeleton wins it, in `flags`.
fn outcome<'id>(
    fx: &Fixture<'id>,
    m: &mut Model<'id>,
    game: &Game<'id>,
    skel: &Skeleton<'id>,
    flags: &mut Vec<(Symbol<'id>, bool)>,
) -> bool {
    match (game, skel) {
        (Game::Atom(f), Skeleton::Leaf) => fx.holds(m, *f),
        (Game::Forall(x, g), Skeleton::Forall(n)) => {
            let v = lookup(m, n.skolem());
            assign(m, *x, &v);
            outcome(fx, m, g, n.next(), flags)
        }
        // Every branch is played, so that every flag gets its value.
        (Game::Exists(x, g), Skeleton::Exists(n)) => n.moves().fold(false, |won, (mv, s)| {
            let v = move_value(fx, m, mv);
            assign(m, *x, &v);
            outcome(fx, m, g, s, flags) || won
        }),
        (Game::Or(gs), Skeleton::Or(n)) => n.choices().fold(false, |won, (i, s)| {
            outcome(fx, m, disjunct(gs, i), s, flags) || won
        }),
        (Game::And(gs), Skeleton::And(n)) => {
            gs.iter()
                .zip(n.conjuncts())
                .fold(true, |won, (g, (flag, s))| {
                    let w = outcome(fx, m, g, s, flags);
                    flags.push((flag, w));
                    w && won
                })
        }
        _ => panic!("the skeleton does not fit the game"),
    }
}

/// The number of leaves of `skel`.
fn leaves(skel: &Skeleton<'_>) -> usize {
    match skel {
        Skeleton::Leaf => 1,
        Skeleton::Forall(n) => leaves(n.next()),
        Skeleton::Exists(n) => n.moves().map(|(_, s)| leaves(s)).sum(),
        Skeleton::Or(n) => n.choices().map(|(_, s)| leaves(s)).sum(),
        Skeleton::And(n) => n.conjuncts().map(|(_, s)| leaves(s)).sum(),
    }
}

/// The skeleton's own symbols: skolems and flags.
fn own_symbols<'id>(skel: &Skeleton<'id>, into: &mut SymbolSet<'id>) {
    match skel {
        Skeleton::Leaf => {}
        Skeleton::Forall(n) => {
            into.insert(n.skolem());
            own_symbols(n.next(), into);
        }
        Skeleton::Exists(n) => n.moves().for_each(|(_, s)| own_symbols(s, into)),
        Skeleton::Or(n) => n.choices().for_each(|(_, s)| own_symbols(s, into)),
        Skeleton::And(n) => n.conjuncts().for_each(|(flag, s)| {
            into.insert(flag);
            own_symbols(s, into);
        }),
    }
}

/// Check that `losing` is a losing formula of `skel` in `m` (with skolems
/// assigned): with each flag true exactly when its conjunct is won, it
/// holds exactly when the skeleton loses; and if the skeleton wins, it
/// holds for no values of the flags (all of them, if there are few, else
/// some `guess`ed ones).
fn check_losing<'id>(
    fx: &Fixture<'id>,
    m: &mut Model<'id>,
    game: &Game<'id>,
    skel: &Skeleton<'id>,
    losing: Formula<'id>,
    guess: &mut Chooser,
) -> Result<(), TestCaseError> {
    let mut flags = Vec::new();
    let won = outcome(fx, m, game, skel, &mut flags);
    let mut truthful = m.clone();
    for (flag, w) in &flags {
        assign(&mut truthful, *flag, &Val::Bool(*w));
    }
    prop_assert_eq!(skel.plays(), leaves(skel));
    prop_assert_eq!(fx.holds(&truthful, losing), !won, "truthful flags");
    if won {
        let exhaustive = flags.len() <= 10;
        let tries = if exhaustive {
            1_usize << flags.len()
        } else {
            64
        };
        for bits in 0..tries {
            let mut other = m.clone();
            for (k, (flag, _)) in flags.iter().enumerate() {
                let value = if exhaustive {
                    bits >> k & 1 == 1
                } else {
                    guess.pick(2) == 1
                };
                assign(&mut other, *flag, &Val::Bool(value));
            }
            prop_assert!(!fx.holds(&other, losing), "holds for other flags");
        }
    }
    // Only the skeleton's symbols and the game's parameters occur.
    let mut allowed = SymbolSet::new();
    own_symbols(skel, &mut allowed);
    allowed.extend(fx.all_symbols());
    let extra: Vec<_> = fx
        .ctx
        .symbols(losing)
        .difference(&allowed)
        .copied()
        .collect();
    prop_assert!(extra.is_empty(), "losing formula mentions {:?}", extra);
    Ok(())
}

/// The number of nodes with a single choice (`Exists` with one move, `Or`
/// with one disjunct) that start `skel`.
fn single_choices(skel: &Skeleton<'_>) -> usize {
    let next = match skel {
        Skeleton::Exists(n) if n.moves().count() == 1 => n.moves().next().map(|(_, s)| s),
        Skeleton::Or(n) if n.choices().count() == 1 => n.choices().next().map(|(_, s)| s),
        _ => None,
    };
    next.map_or(0, |s| 1 + single_choices(s))
}

proptest! {
    #![proptest_config(ProptestConfig::with_cases(128))]

    /// The losing formula holds (for some flags) exactly when the skeleton
    /// loses against the skolems' values.
    #[test]
    fn losing_formula_is_losing(
        phi in formula(),
        m in model(),
        choices in prop::collection::vec(any::<u8>(), 0..48),
    ) {
        with_fixture(|fx| {
            let phi = closed(fx, &phi, &m);
            let game = Game::normalize(&mut fx.ctx, phi).map_err(fail)?;
            let mut ch = Chooser::new(choices);
            let skel = random_skeleton(fx, &game, &mut Vec::new(), &mut ch);
            skel.check(&fx.ctx, &game).map_err(fail)?;
            let losing = skel.losing_formula(&mut fx.ctx, &game).map_err(fail)?;
            let mut m = fx.model(&m);
            assign_skolems(fx, &mut m, &skel, &mut ch);
            check_losing(fx, &mut m, &game, &skel, losing, &mut ch)
        })?;
    }

    /// Splitting off a skeleton's prefix of single choices takes all of
    /// them, and putting it back gives the same skeleton.
    #[test]
    fn prefixes_split_and_rejoin(
        phi in formula(),
        m in model(),
        choices in prop::collection::vec(any::<u8>(), 0..48),
    ) {
        with_fixture(|fx| {
            let phi = closed(fx, &phi, &m);
            let game = Game::normalize(&mut fx.ctx, phi).map_err(fail)?;
            let mut ch = Chooser::new(choices);
            let skel = random_skeleton(fx, &game, &mut Vec::new(), &mut ch);
            let (single, plays) = (single_choices(&skel), skel.plays());
            let (prefix, rest) = skel.into_prefix();
            prop_assert_eq!(prefix.len(), single);
            prop_assert_eq!(single_choices(&rest), 0);
            let rejoined = Skeleton::with_prefix(prefix, rest);
            rejoined.check(&fx.ctx, &game).map_err(fail)?;
            prop_assert_eq!(single_choices(&rejoined), single);
            prop_assert_eq!(rejoined.plays(), plays);
            Ok(())
        })?;
    }

    /// Extending a skeleton unions its plays, and the losing formula with
    /// the extensions' formulas is a losing formula of the union. (Several
    /// extensions, so that unions often win by combining plays.)
    #[test]
    fn extension_is_union(
        phi in formula(),
        m in model(),
        extensions in 1_usize..=4,
        choices in prop::collection::vec(any::<u8>(), 0..96),
    ) {
        with_fixture(|fx| {
            let phi = closed(fx, &phi, &m);
            let game = Game::normalize(&mut fx.ctx, phi).map_err(fail)?;
            let mut ch = Chooser::new(choices);
            let mut skel = random_skeleton(fx, &game, &mut Vec::new(), &mut ch);
            let mut m = fx.model(&m);
            assign_skolems(fx, &mut m, &skel, &mut ch);
            let mut losing = vec![skel.losing_formula(&mut fx.ctx, &game).map_err(fail)?];
            for _ in 0..extensions {
                let other = random_skeleton(fx, &game, &mut Vec::new(), &mut ch);
                assign_skolems(fx, &mut m, &other, &mut ch);
                let (plays, other_plays) = (skel.plays(), other.plays());
                let won = outcome(fx, &mut m.clone(), &game, &skel, &mut Vec::new());
                losing.extend(skel.extend(&mut fx.ctx, &game, other).map_err(fail)?);
                let conjunction = fx.ctx.mk_and(&losing);
                check_losing(fx, &mut m, &game, &skel, conjunction, &mut ch)?;
                prop_assert!(skel.plays() >= plays.max(other_plays));
                prop_assert!(skel.plays() <= plays + other_plays);
                let union_won = outcome(fx, &mut m.clone(), &game, &skel, &mut Vec::new());
                prop_assert!(union_won || !won, "extending lost a won play");
            }
            Ok(())
        })?;
    }

    /// Extending a skeleton with one that has the same choices adds
    /// nothing.
    #[test]
    fn extension_by_the_same_choices_adds_nothing(
        phi in formula(),
        m in model(),
        choices in prop::collection::vec(any::<u8>(), 0..48),
    ) {
        with_fixture(|fx| {
            let phi = closed(fx, &phi, &m);
            let game = Game::normalize(&mut fx.ctx, phi).map_err(fail)?;
            let mut skel = random_skeleton(fx, &game, &mut Vec::new(), &mut Chooser::new(choices.clone()));
            let same = random_skeleton(fx, &game, &mut Vec::new(), &mut Chooser::new(choices));
            let plays = skel.plays();
            let added = skel.extend(&mut fx.ctx, &game, same).map_err(fail)?;
            prop_assert_eq!(skel.plays(), plays);
            // Only implications for flags, which the old formula already
            // implies.
            let mut m = fx.model(&m);
            let mut ch = Chooser::new(Vec::new());
            assign_skolems(fx, &mut m, &skel, &mut ch);
            let losing = skel.losing_formula(&mut fx.ctx, &game).map_err(fail)?;
            let added = fx.ctx.mk_and(&added);
            let both = fx.ctx.mk_and(&[losing, added]);
            check_losing(fx, &mut m, &game, &skel, both, &mut ch)
        })?;
    }

    /// The simple skeleton is a skeleton for the game, with one play per
    /// conjunct reached.
    #[test]
    fn simple_skeleton_fits(phi in formula(), m in model()) {
        with_fixture(|fx| {
            let phi = closed(fx, &phi, &m);
            let game = Game::normalize(&mut fx.ctx, phi).map_err(fail)?;
            let skel = Skeleton::simple(&mut fx.ctx, &game).map_err(fail)?;
            skel.check(&fx.ctx, &game).map_err(fail)?;
            let negated = game.negate(&mut fx.ctx);
            let unsat = Skeleton::simple(&mut fx.ctx, &negated).map_err(fail)?;
            unsat.check(&fx.ctx, &negated).map_err(fail)?;
            Ok(())
        })?;
    }
}

/// Misuse is reported, not ignored.
#[test]
fn misuse_is_reported() {
    crate::syntax::Context::scope(|mut ctx| {
        let x = ctx.mk_symbol("x", Typ::Real);
        let n = ctx.mk_symbol("n", Typ::Int);
        let arr = ctx.mk_symbol("a", Typ::Arr);
        let xc = crate::syntax::testing::arith(ctx.mk_const(x).unwrap_or_else(|e| panic!("{e:?}")));
        let zero = ctx.mk_zero();
        let atom = ctx.mk_leq(xc, zero);
        let leaf = || Box::new(Game::Atom(atom));
        let exists_x = Game::Exists(x, leaf());
        let forall_x = Game::Forall(x, leaf());

        // A skeleton of the wrong shape.
        let skel = Skeleton::simple(&mut ctx, &exists_x).unwrap_or_else(|e| panic!("{e}"));
        assert!(matches!(
            skel.check(&ctx, &forall_x),
            Err(GameError::Mismatch(_))
        ));
        assert!(matches!(
            skel.losing_formula(&mut ctx, &forall_x),
            Err(GameError::Mismatch(_))
        ));

        // A move of the wrong type, and one out of scope.
        let bad = Skeleton::exists(x, Move::Bool(true), Skeleton::Leaf);
        assert!(matches!(
            bad.check(&ctx, &exists_x),
            Err(GameError::BadMove { .. })
        ));
        let y = ctx.mk_symbol("y", Typ::Real);
        let yc = crate::syntax::testing::arith(ctx.mk_const(y).unwrap_or_else(|e| panic!("{e:?}")));
        let inner = ctx.mk_leq(xc, yc);
        let nested = Game::Exists(x, Box::new(Game::Forall(y, Box::new(Game::Atom(inner)))));
        let early = Skeleton::exists(
            x,
            Move::Real(QQVector::of_term(dim_of_sym(y), QQ::one())),
            Skeleton::forall(&mut ctx, y, Skeleton::Leaf),
        );
        assert!(matches!(
            early.check(&ctx, &nested),
            Err(GameError::OutOfScope { .. })
        ));
        // An Int move must be over numeric symbols.
        let int_game = Game::Exists(n, leaf());
        let p = ctx.mk_symbol("p", Typ::Bool);
        let vt = IntVirtualTerm::new(
            QQVector::of_term(dim_of_sym(p), QQ::one()),
            Round::Floor,
            ZZ::zero(),
        );
        let mixed = Skeleton::exists(n, Move::Int(vt), Skeleton::Leaf);
        assert!(matches!(
            mixed.check(&ctx, &int_game),
            Err(GameError::BadMove { .. })
        ));

        // Extending with a misfit leaves the skeleton as it was.
        let mut skel = skel;
        let before = skel.plays();
        let misfit = Skeleton::forall(&mut ctx, x, Skeleton::Leaf);
        assert!(skel.extend(&mut ctx, &exists_x, misfit).is_err());
        assert_eq!(skel.plays(), before);

        // No moves for arrays; ill-formed games.
        let arr_game = Game::Exists(arr, leaf());
        assert!(matches!(
            Skeleton::simple(&mut ctx, &arr_game),
            Err(GameError::Unsupported { .. })
        ));
        assert!(matches!(
            Game::And(Vec::new()).check(&ctx),
            Err(GameError::IllFormed(_))
        ));
        let open = ctx.mk_var(0, TypFo::Bool);
        let open = crate::syntax::testing::as_formula(open);
        assert!(matches!(
            Game::Atom(open).check(&ctx),
            Err(GameError::IllFormed(_))
        ));
        let quantified = ctx
            .mk_exists("z", TypFo::Bool, open)
            .unwrap_or_else(|e| panic!("{e:?}"));
        assert!(matches!(
            Game::Atom(quantified).check(&ctx),
            Err(GameError::IllFormed(_))
        ));
        assert_eq!(Game::normalize(&mut ctx, open), Err(GameError::NotClosed));
    });
}

/// A union can win by combining plays that each win only some conjuncts:
/// in `(exists x. x = 1) && (exists y. y = 2)`, one skeleton plays `x := 0,
/// y := 2` and the other `x := 1, y := 0`.
#[test]
fn extension_combines_conjuncts() {
    let result = with_fixture(|fx| {
        let x = fx.ctx.mk_symbol("x", Typ::Real);
        let y = fx.ctx.mk_symbol("y", Typ::Real);
        let (xc, yc) = (fx.arith_const(x), fx.arith_const(y));
        let (one, two) = (fx.ctx.mk_int(1), fx.ctx.mk_int(2));
        let (x_is_1, y_is_2) = (fx.ctx.mk_eq(xc, one), fx.ctx.mk_eq(yc, two));
        let game = Game::And(vec![
            Game::Exists(x, Box::new(Game::Atom(x_is_1))),
            Game::Exists(y, Box::new(Game::Atom(y_is_2))),
        ]);
        let constant = |k: i64| Move::Real(QQVector::of_term(CONST_DIM, QQ::of_i64(k)));
        let mut skeleton = |a: i64, b: i64| {
            let conjuncts = vec![
                Skeleton::exists(x, constant(a), Skeleton::Leaf),
                Skeleton::exists(y, constant(b), Skeleton::Leaf),
            ];
            Skeleton::and(&mut fx.ctx, conjuncts)
        };
        let (mut skel, other) = (skeleton(0, 2), skeleton(1, 0));
        let mut losing = vec![skel.losing_formula(&mut fx.ctx, &game).map_err(fail)?];
        losing.extend(skel.extend(&mut fx.ctx, &game, other).map_err(fail)?);
        let losing = fx.ctx.mk_and(&losing);
        let mut m = fx.model(&crate::syntax::testing::ModelR {
            ints: vec![0; 2],
            reals: vec![(0, 1); 2],
            props: vec![false; 2],
            arrays: vec![(0, Vec::new()); 2],
            free: Vec::new(),
        });
        let mut flags = Vec::new();
        prop_assert!(outcome(fx, &mut m, &game, &skel, &mut flags));
        let mut ch = Chooser::new(Vec::new());
        check_losing(fx, &mut m, &game, &skel, losing, &mut ch)
    });
    if let Err(e) = result {
        panic!("{e}");
    }
}

/// `t` with its `Int` constants made `Real` ones.
fn real_term(t: TermR) -> TermR {
    let each = |ts: Vec<TermR>| ts.into_iter().map(real_term).collect();
    match t {
        TermR::IntConst(k) => TermR::RealConst(k),
        TermR::Add(ts) => TermR::Add(each(ts)),
        TermR::Mul(ts) => TermR::Mul(each(ts)),
        TermR::Neg(a) => TermR::Neg(Box::new(real_term(*a))),
        TermR::Div(a, b) => TermR::Div(Box::new(real_term(*a)), Box::new(real_term(*b))),
        t => t,
    }
}

/// `f` over reals only: `Int` quantifiers and constants made `Real`.
/// (Free variables are replaced by values.)
fn reals(f: FormulaR) -> FormulaR {
    let each = |fs: Vec<FormulaR>| fs.into_iter().map(reals).collect();
    let typ = |t| if t == TypFo::Int { TypFo::Real } else { t };
    match f {
        FormulaR::Cmp(op, a, b) => FormulaR::Cmp(op, real_term(a), real_term(b)),
        FormulaR::Exists(t, g) => FormulaR::Exists(typ(t), Box::new(reals(*g))),
        FormulaR::Forall(t, g) => FormulaR::Forall(typ(t), Box::new(reals(*g))),
        FormulaR::Not(g) => FormulaR::Not(Box::new(reals(*g))),
        FormulaR::And(gs) => FormulaR::And(each(gs)),
        FormulaR::Or(gs) => FormulaR::Or(each(gs)),
        FormulaR::Ite(c, t, e) => FormulaR::Ite(
            Box::new(reals(*c)),
            Box::new(reals(*t)),
            Box::new(reals(*e)),
        ),
        leaf => leaf,
    }
}

/// `f` with its `Real` quantifiers made `Int` ones.
fn ints(f: FormulaR) -> FormulaR {
    let each = |fs: Vec<FormulaR>| fs.into_iter().map(ints).collect();
    let typ = |t| if t == TypFo::Real { TypFo::Int } else { t };
    match f {
        FormulaR::Exists(t, g) => FormulaR::Exists(typ(t), Box::new(ints(*g))),
        FormulaR::Forall(t, g) => FormulaR::Forall(typ(t), Box::new(ints(*g))),
        FormulaR::Not(g) => FormulaR::Not(Box::new(ints(*g))),
        FormulaR::And(gs) => FormulaR::And(each(gs)),
        FormulaR::Or(gs) => FormulaR::Or(each(gs)),
        FormulaR::Ite(c, t, e) => {
            FormulaR::Ite(Box::new(ints(*c)), Box::new(ints(*t)), Box::new(ints(*e)))
        }
        leaf => leaf,
    }
}

/// Formulas from `inner` under a prefix of one to three quantifiers of
/// type `typ`, so that most games alternate.
fn quantified(
    inner: impl Strategy<Value = FormulaR>,
    typ: TypFo,
) -> impl Strategy<Value = FormulaR> {
    (prop::collection::vec(any::<bool>(), 1..=3), inner).prop_map(move |(prefix, f)| {
        prefix.into_iter().fold(f, |g, exists| {
            if exists {
                FormulaR::Exists(typ, Box::new(g))
            } else {
                FormulaR::Forall(typ, Box::new(g))
            }
        })
    })
}

/// Formulas from `inner` under a prefix of one to three quantifiers, each
/// over `Int` or `Real`.
fn mixed_quantified(inner: impl Strategy<Value = FormulaR>) -> impl Strategy<Value = FormulaR> {
    (prop::collection::vec(any::<(bool, bool)>(), 1..=3), inner).prop_map(|(prefix, f)| {
        prefix.into_iter().fold(f, |g, (exists, int)| {
            let typ = if int { TypFo::Int } else { TypFo::Real };
            if exists {
                FormulaR::Exists(typ, Box::new(g))
            } else {
                FormulaR::Forall(typ, Box::new(g))
            }
        })
    })
}

/// Does SAT, playing `s` in `game`, beat UNSAT playing `c` (a skeleton
/// for the negated game), from `m`? Each player chooses among its
/// skeleton's choices, and plays the other's moves where it has a
/// `Forall`.
fn versus<'id>(
    fx: &Fixture<'id>,
    m: &mut Model<'id>,
    game: &Game<'id>,
    s: &Skeleton<'id>,
    c: &Skeleton<'id>,
) -> bool {
    match (game, s, c) {
        (Game::Atom(f), Skeleton::Leaf, Skeleton::Leaf) => fx.holds(m, *f),
        (Game::Forall(x, g), Skeleton::Forall(sn), Skeleton::Exists(cn)) => {
            cn.moves().all(|(mv, sub)| {
                let v = move_value(fx, m, mv);
                assign(m, *x, &v);
                versus(fx, m, g, sn.next(), sub)
            })
        }
        (Game::Exists(x, g), Skeleton::Exists(sn), Skeleton::Forall(cn)) => {
            sn.moves().any(|(mv, sub)| {
                let v = move_value(fx, m, mv);
                assign(m, *x, &v);
                versus(fx, m, g, sub, cn.next())
            })
        }
        (Game::And(gs), Skeleton::And(sn), Skeleton::Or(cn)) => {
            let conjuncts: Vec<_> = sn.conjuncts().map(|(_, sub)| sub).collect();
            cn.choices().all(|(i, sub)| match conjuncts.get(i) {
                Some(mine) => versus(fx, m, disjunct(gs, i), mine, sub),
                None => panic!("no conjunct {i}"),
            })
        }
        (Game::Or(gs), Skeleton::Or(sn), Skeleton::And(cn)) => {
            let conjuncts: Vec<_> = cn.conjuncts().map(|(_, sub)| sub).collect();
            sn.choices().any(|(i, sub)| match conjuncts.get(i) {
                Some(theirs) => versus(fx, m, disjunct(gs, i), sub, theirs),
                None => panic!("no conjunct {i}"),
            })
        }
        _ => panic!("the skeletons do not fit the game"),
    }
}

/// A counter-strategy to a skeleton that loses from a model beats the
/// skeleton outright: whatever the skeleton's player chooses.
fn counter_beats(phi: &FormulaR, m: &ModelR, choices: Vec<u8>) -> Result<(), TestCaseError> {
    with_fixture(|fx| {
        let phi = closed(fx, phi, m);
        let game = Game::normalize(&mut fx.ctx, phi).map_err(fail)?;
        let mut ch = Chooser::new(choices);
        let skel = random_skeleton(fx, &game, &mut Vec::new(), &mut ch);
        let mut m = fx.model(m);
        assign_skolems(fx, &mut m, &skel, &mut ch);
        if outcome(fx, &mut m.clone(), &game, &skel, &mut Vec::new()) {
            return Ok(());
        }
        let (interp, _) = fx.interpretation(&m);
        let counter = counter_strategy(&mut fx.ctx, &mut ModelBased, &interp, &game, &skel)
            .map_err(fail)?
            .ok_or_else(|| TestCaseError::fail("no counter-strategy to a losing skeleton"))?;
        let negated = game.negate(&mut fx.ctx);
        counter.check(&fx.ctx, &negated).map_err(fail)?;
        prop_assert!(!versus(fx, &mut m, &game, &skel, &counter));
        Ok(())
    })
}

proptest! {
    #![proptest_config(ProptestConfig::with_cases(128))]

    #[test]
    fn counter_strategies_win_over_reals(
        phi in quantified(linear_formula(true), TypFo::Real).prop_map(reals),
        m in model(),
        choices in prop::collection::vec(any::<u8>(), 0..48),
    ) {
        counter_beats(&phi, &m, choices)?;
    }

    #[test]
    fn counter_strategies_win_over_integers(
        phi in quantified(presburger_formula(true), TypFo::Int).prop_map(ints),
        m in model(),
        choices in prop::collection::vec(any::<u8>(), 0..48),
    ) {
        counter_beats(&phi, &m, choices)?;
    }

    #[test]
    fn counter_strategies_win_over_mixed_arithmetic(
        phi in mixed_quantified(mixed_formula(true)),
        m in model(),
        choices in prop::collection::vec(any::<u8>(), 0..48),
    ) {
        counter_beats(&phi, &m, choices)?;
    }
}

/// Strategy improvement against the SMT backends: it agrees with the
/// solver, and its winning skeletons win.
#[cfg(any(feature = "z3", feature = "cvc5"))]
mod solving {
    use proptest::prelude::*;

    use super::{fail, ints, mixed_quantified, quantified, reals};
    use crate::quantifier::strategy::{
        Game, Schedule, SolveError, Step, StrategyImprovement, Winner,
    };
    use crate::smt::{Backend, SatResult, SmtSolver, Solver};
    use crate::syntax::testing::{
        linear_formula, mixed_formula, model, presburger_formula, with_fixture, Fixture, FormulaR,
        ModelR,
    };
    use crate::syntax::TypFo;

    /// Milliseconds a check may take before answering `Unknown`.
    const TIMEOUT: u32 = 2_000;

    fn solver<'id, B: Backend + Default>() -> Result<SmtSolver<'id, B>, TestCaseError> {
        let mut s = SmtSolver::with_backend(B::default());
        s.set_timeout(Some(TIMEOUT)).map_err(fail)?;
        Ok(s)
    }

    /// A schedule to test: the steps of `steps`, round by round across all
    /// levels, cycling (empty: always global).
    fn schedule(steps: Vec<bool>) -> impl Schedule {
        let mut k = 0;
        move |_, _| {
            let local = steps.get(k % steps.len().max(1)).copied().unwrap_or(false);
            k += 1;
            if local {
                Step::Local
            } else {
                Step::Global
            }
        }
    }

    fn steps() -> impl Strategy<Value = Vec<bool>> {
        prop_oneof![
            Just(vec![false]),
            Just(vec![true]),
            prop::collection::vec(any::<bool>(), 1..6),
        ]
    }

    /// The closed game of `phi` at the values of `m`, without miniscoping.
    fn game_of<'id>(
        fx: &mut Fixture<'id>,
        phi: &FormulaR,
        m: &ModelR,
    ) -> Result<Game<'id>, TestCaseError> {
        let open = fx.formula(phi);
        let phi = fx.at_free_values(m, open);
        let mut game = Game::normalize(&mut fx.ctx, phi).map_err(fail)?;
        for c in fx.ctx.symbols(phi) {
            game = Game::Exists(c, Box::new(game));
        }
        Ok(game)
    }

    /// Strategy improvement decides `phi` (closed at the values of `m`) as
    /// the solver does.
    fn agrees<B: Backend + Default>(
        steps: Vec<bool>,
        phi: &FormulaR,
        m: &ModelR,
    ) -> Result<(), TestCaseError> {
        with_fixture(|fx| {
            let open = fx.formula(phi);
            let phi = fx.at_free_values(m, open);
            let expected = solver::<B>()?.check(&fx.ctx, &[phi]).map_err(fail)?;
            if expected == SatResult::Unknown {
                return Err(TestCaseError::reject("solver unknown"));
            }
            let mut si = StrategyImprovement::new(solver::<B>()?).schedule(schedule(steps));
            let found = si.simsat(&mut fx.ctx, phi).map_err(fail)?;
            if found == SatResult::Unknown {
                return Err(TestCaseError::reject("simsat unknown"));
            }
            prop_assert_eq!(found, expected, "{}", fx.ctx.display(phi));
            Ok(())
        })
    }

    /// The winner's skeleton wins: its losing formula is unsatisfiable.
    /// And local steps recurse once per block of the game's choices: the
    /// active player never moves first at a level, so the level at depth
    /// `d` plays from the opponent's `d+1`st block.
    fn winner_wins<B: Backend + Default>(
        steps: Vec<bool>,
        phi: &FormulaR,
        m: &ModelR,
    ) -> Result<(), TestCaseError> {
        with_fixture(|fx| {
            let game = game_of(fx, phi, m)?;
            let all_global = !steps.contains(&true);
            let mut si = StrategyImprovement::new(solver::<B>()?).schedule(schedule(steps));
            let (skel, played) = match si.winner(&mut fx.ctx, &game) {
                Ok(Winner::Sat(skel)) => (skel, game.clone()),
                Ok(Winner::Unsat(skel)) => {
                    let negated = game.negate(&mut fx.ctx);
                    (skel, negated)
                }
                Err(SolveError::Unknown(_)) => return Err(TestCaseError::reject("unknown")),
                Err(e) => return Err(fail(e)),
            };
            let stats = si.stats();
            let depth = stats.max_depth;
            prop_assert_eq!(stats.levels > 1, depth > 0);
            if all_global {
                prop_assert_eq!(depth, 0);
            } else {
                prop_assert!(
                    depth <= blocks(&game),
                    "depth {} for {} blocks",
                    depth,
                    blocks(&game)
                );
            }
            let losing = skel.losing_formula(&mut fx.ctx, &played).map_err(fail)?;
            let r = si.solver_mut().check(&fx.ctx, &[losing]).map_err(fail)?;
            prop_assert_ne!(r, SatResult::Sat);
            Ok(())
        })
    }

    /// The most blocks of choices of one player on a play of `game`.
    fn blocks(game: &Game<'_>) -> usize {
        fn go(game: &Game<'_>, last: Option<bool>) -> usize {
            let (sat, children): (bool, Vec<&Game<'_>>) = match game {
                Game::Atom(_) => return 0,
                Game::Exists(_, g) => (true, vec![&**g]),
                Game::Or(gs) => (true, gs.iter().collect()),
                Game::Forall(_, g) => (false, vec![&**g]),
                Game::And(gs) => (false, gs.iter().collect()),
            };
            let new = usize::from(last != Some(sat));
            new + children
                .into_iter()
                .map(|g| go(g, Some(sat)))
                .max()
                .unwrap_or(0)
        }
        go(game, None)
    }

    macro_rules! backend_tests {
        ($name:ident, $feature:literal, $backend:ty) => {
            #[cfg(feature = $feature)]
            mod $name {
                use super::*;

                proptest! {
                    #![proptest_config(ProptestConfig::with_cases(64))]

                    #[test]
                    fn simsat_agrees_over_reals(
                        steps in steps(),
                        phi in quantified(linear_formula(true), TypFo::Real).prop_map(reals),
                        m in model(),
                    ) {
                        agrees::<$backend>(steps, &phi, &m)?;
                    }

                    #[test]
                    fn simsat_agrees_over_integers(
                        steps in steps(),
                        phi in quantified(presburger_formula(true), TypFo::Int).prop_map(ints),
                        m in model(),
                    ) {
                        agrees::<$backend>(steps, &phi, &m)?;
                    }

                    #[test]
                    fn simsat_agrees_over_mixed_arithmetic(
                        steps in steps(),
                        phi in mixed_quantified(mixed_formula(true)),
                        m in model(),
                    ) {
                        agrees::<$backend>(steps, &phi, &m)?;
                    }

                    #[test]
                    fn winning_skeletons_win_over_mixed_arithmetic(
                        steps in steps(),
                        phi in mixed_quantified(mixed_formula(true)),
                        m in model(),
                    ) {
                        winner_wins::<$backend>(steps, &phi, &m)?;
                    }

                    #[test]
                    fn winning_skeletons_win(
                        steps in steps(),
                        phi in quantified(linear_formula(true), TypFo::Real).prop_map(reals),
                        m in model(),
                    ) {
                        winner_wins::<$backend>(steps, &phi, &m)?;
                    }
                }
            }
        };
    }

    backend_tests!(z3, "z3", crate::smt::z3::Z3);
    backend_tests!(cvc5, "cvc5", crate::smt::cvc5::Cvc5);
}

/// Countering a move over a floor atom keeps the atom's definition: in
/// `forall r. exists n. 0 <= n`, SAT playing `n := floor(r)` loses at
/// negative `r`, and UNSAT's counter-move for `r` must stay negative,
/// though `r` occurs in the cube only inside `floor(r)`.
#[test]
fn counter_strategies_keep_floor_atoms() {
    let result = with_fixture(|fx| {
        let r = fx.ctx.mk_symbol("r", Typ::Real);
        let n = fx.ctx.mk_symbol("n", Typ::Int);
        let (rc, nc) = (fx.arith_const(r), fx.arith_const(n));
        let zero = fx.ctx.mk_zero();
        let atom = fx.ctx.mk_leq(zero, nc);
        let game = Game::Forall(r, Box::new(Game::Exists(n, Box::new(Game::Atom(atom)))));
        let floor = dim_of_term(fx.ctx.mk_floor(rc));
        let mv = IntVirtualTerm::new(
            QQVector::of_term(floor, QQ::one()),
            Round::Floor,
            ZZ::zero(),
        );
        let exists = Skeleton::exists(n, Move::Int(mv), Skeleton::Leaf);
        let skel = Skeleton::forall(&mut fx.ctx, r, exists);
        let Skeleton::Forall(node) = &skel else {
            panic!("a Forall skeleton");
        };
        let mut m = fx.model(&ModelR {
            ints: vec![0; 2],
            reals: vec![(0, 1); 2],
            props: vec![false; 2],
            arrays: vec![(0, Vec::new()); 2],
            free: Vec::new(),
        });
        m.set_const(node.skolem(), crate::num::testing::frac(-3, 2));
        let (interp, _) = fx.interpretation(&m);
        let counter = counter_strategy(&mut fx.ctx, &mut ModelBased, &interp, &game, &skel)
            .map_err(fail)?
            .ok_or_else(|| TestCaseError::fail("no counter-strategy at r = -3/2"))?;
        prop_assert!(!versus(fx, &mut m, &game, &skel, &counter));
        Ok(())
    });
    if let Err(e) = result {
        panic!("{e}");
    }
}

/// Countering an `Int` move keeps the divisibility it relies on: in
/// `forall y. exists x. 2*x = y`, SAT playing `x := floor(y/2)` loses at
/// odd `y`, and UNSAT's counter-move for `y` must stay odd.
#[test]
fn counter_strategies_keep_divisibility() {
    let result = with_fixture(|fx| {
        let x = fx.ctx.mk_symbol("x", Typ::Int);
        let y = fx.ctx.mk_symbol("y", Typ::Int);
        let (xc, yc) = (fx.arith_const(x), fx.arith_const(y));
        let two = fx.ctx.mk_int(2);
        let twice = fx.ctx.mk_mul(&[two, xc]);
        let atom = fx.ctx.mk_eq(twice, yc);
        let game = Game::Forall(y, Box::new(Game::Exists(x, Box::new(Game::Atom(atom)))));
        let half = IntVirtualTerm::new(
            QQVector::of_term(dim_of_sym(y), QQ::of_i64(2).inverse()),
            Round::Floor,
            ZZ::zero(),
        );
        let exists = Skeleton::exists(x, Move::Int(half), Skeleton::Leaf);
        let skel = Skeleton::forall(&mut fx.ctx, y, exists);
        let Skeleton::Forall(n) = &skel else {
            panic!("a Forall skeleton");
        };
        let mut m = fx.model(&ModelR {
            ints: vec![0; 2],
            reals: vec![(0, 1); 2],
            props: vec![false; 2],
            arrays: vec![(0, Vec::new()); 2],
            free: Vec::new(),
        });
        m.set_const(n.skolem(), QQ::of_i64(1));
        let (interp, _) = fx.interpretation(&m);
        let counter = counter_strategy(&mut fx.ctx, &mut ModelBased, &interp, &game, &skel)
            .map_err(fail)?
            .ok_or_else(|| TestCaseError::fail("no counter-strategy at y = 1"))?;
        prop_assert!(!versus(fx, &mut m, &game, &skel, &counter));
        Ok(())
    });
    if let Err(e) = result {
        panic!("{e}");
    }
}

/// Games and skeletons of formulas nested far deeper than a small thread
/// stack allows for plain recursion.
mod deep {
    use super::{fail, Game, Skeleton};
    use crate::syntax::{Context, Expr, Formula, TypFo};
    use proptest::test_runner::TestCaseError;

    /// Stack for the test threads: far less than plain recursion over the
    /// games below needs.
    const STACK: usize = 256 * 1024;

    /// Run `f` on a thread with a [`STACK`]-byte stack.
    fn on_small_stack(
        f: impl FnOnce() -> Result<(), TestCaseError> + Send + 'static,
    ) -> Result<(), TestCaseError> {
        let handle = std::thread::Builder::new()
            .stack_size(STACK)
            .spawn(f)
            .map_err(fail)?;
        handle
            .join()
            .map_err(|_| TestCaseError::fail("the thread panicked"))?
    }

    /// `forall x_1. exists x_2. ... (depth alternating quantifiers) x_1 < x_depth`,
    /// which holds when the innermost quantifier is `exists`.
    fn alternating<'id>(ctx: &mut Context<'id>, depth: u32) -> Result<Formula<'id>, TestCaseError> {
        let (Expr::ArithTerm(outer), Expr::ArithTerm(inner)) = (
            ctx.mk_var(depth - 1, TypFo::Real),
            ctx.mk_var(0, TypFo::Real),
        ) else {
            return Err(TestCaseError::fail("variables are terms"));
        };
        let mut phi = ctx.mk_lt(outer, inner);
        for i in 0..depth {
            phi = if i % 2 == 0 {
                ctx.mk_exists("x", TypFo::Real, phi)
            } else {
                ctx.mk_forall("x", TypFo::Real, phi)
            }
            .map_err(fail)?;
        }
        Ok(phi)
    }

    /// Every operation on a game and skeleton 2,000 quantifiers deep works
    /// on a small stack, and they agree with each other.
    #[test]
    fn deep_games_and_skeletons_fit_a_small_stack() -> Result<(), TestCaseError> {
        on_small_stack(|| {
            Context::scope(|mut ctx| {
                let depth = 2_000;
                let phi = alternating(&mut ctx, depth)?;
                let game = Game::normalize(&mut ctx, phi).map_err(fail)?;
                let copy = game.clone();
                if copy != game {
                    return Err(TestCaseError::fail("a clone differs"));
                }
                // Negation swaps the players: SAT's quantifiers become
                // UNSAT's.
                let negated = game.negate(&mut ctx);
                let shown = format!("{game:?}");
                let count = |s: &str, q: &str| s.matches(q).count();
                let half = (depth / 2) as usize;
                if count(&shown, "Exists") != half || count(&shown, "Forall") != half {
                    return Err(TestCaseError::fail("Debug misses quantifiers"));
                }
                let swapped = matches!(
                    (&game, &negated),
                    (Game::Forall(x, _), Game::Exists(y, _)) if x == y
                );
                if !swapped || negated.negate(&mut ctx) != game {
                    return Err(TestCaseError::fail(
                        "negation is not an involution swapping players",
                    ));
                }
                let back = game.to_formula(&mut ctx).map_err(fail)?;
                if !ctx.is_closed(back) {
                    return Err(TestCaseError::fail("the game's formula is open"));
                }
                let skeleton = Skeleton::simple(&mut ctx, &game).map_err(fail)?;
                skeleton.check(&ctx, &game).map_err(fail)?;
                if skeleton.plays() != 1 || format!("{skeleton:?}").is_empty() {
                    return Err(TestCaseError::fail("a simple skeleton has one play"));
                }
                skeleton.losing_formula(&mut ctx, &game).map_err(fail)?;
                let mut extended = Skeleton::simple(&mut ctx, &game).map_err(fail)?;
                let other = Skeleton::simple(&mut ctx, &game).map_err(fail)?;
                extended.extend(&mut ctx, &game, other).map_err(fail)?;
                if extended.plays() != 1 {
                    return Err(TestCaseError::fail("extending by the same play adds plays"));
                }
                Ok(())
            })
        })
    }

    /// Strategy improvement decides a deep formula on a small stack.
    #[cfg(feature = "z3")]
    #[test]
    fn simsat_decides_deep_formulas_on_a_small_stack() -> Result<(), TestCaseError> {
        use crate::quantifier::strategy::simsat;
        use crate::smt::{z3::Z3, SatResult, SmtSolver};
        on_small_stack(|| {
            Context::scope(|mut ctx| {
                let mut solver = SmtSolver::with_backend(Z3::default());
                let phi = alternating(&mut ctx, 200)?;
                let result = simsat(&mut ctx, &mut solver, phi).map_err(fail)?;
                if result == SatResult::Sat {
                    Ok(())
                } else {
                    Err(TestCaseError::fail(format!("{result:?}")))
                }
            })
        })
    }
}
