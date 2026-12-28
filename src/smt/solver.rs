//! [`SmtSolver`]: a [`Solver`] on top of any [`Backend`].

use std::collections::BTreeMap;

use hashbrown::{HashMap, HashSet};

use super::{Backend, Error, SatResult, Solver};
use crate::interpretation::Interpretation;
use crate::syntax::{Context, ExprId, Formula, Symbol, TypFo};

/// A [`Solver`] that translates formulas for a [`Backend`].
///
/// Translations are cached, so asserting or assuming a formula that shares
/// structure with earlier ones only translates the new parts.
#[derive(Debug)]
pub struct SmtSolver<'id, B: Backend> {
    pub(super) backend: B,
    /// Translations, keyed by expression and, for expressions with free
    /// variables, the scope they occur in (which fixes what their variables
    /// refer to).
    pub(super) terms: HashMap<(ExprId, u32), B::Term>,
    /// The scopes translations occur in.
    pub(super) scopes: Scopes,
    /// Backend declarations of the symbols seen so far.
    pub(super) symbols: BTreeMap<Symbol<'id>, B::Fun>,
    /// Names given to the backend, to keep them unique.
    pub(super) names: HashSet<String>,
    /// The bound variable for each binder level (the number of binders
    /// around the binder) and type.
    pub(super) bound: HashMap<(u32, TypFo), B::Term>,
    /// Functions standing for `a / 0` and `mod(a, 0)`, once used.
    pub(super) div_by_zero: Option<B::Fun>,
    pub(super) mod_by_zero: Option<B::Fun>,
    /// Constants standing for the parameters of a function value, by
    /// position and type.
    pub(super) params: HashMap<(usize, TypFo), B::Term>,
    /// Boolean constants used to track assumptions (see [`Solver::check`]).
    indicators: Vec<B::Term>,
    /// The assumptions of the last check, if it opened a scope for them.
    assumed: Option<Vec<Formula<'id>>>,
    /// The number of open scopes.
    depth: u32,
    /// The answer of the last check, while still current.
    status: Option<SatResult>,
}

impl<'id, B: Backend> SmtSolver<'id, B> {
    /// A solver using `backend`, which should have no assertions.
    pub fn with_backend(backend: B) -> Self {
        Self {
            backend,
            terms: HashMap::new(),
            scopes: Scopes::default(),
            symbols: BTreeMap::new(),
            names: HashSet::new(),
            bound: HashMap::new(),
            div_by_zero: None,
            mod_by_zero: None,
            params: HashMap::new(),
            indicators: Vec::new(),
            assumed: None,
            depth: 0,
            status: None,
        }
    }

    /// Limit each check to about `millis` milliseconds (after which it
    /// answers `Unknown`), or remove the limit.
    ///
    /// # Errors
    ///
    /// Returns [`Error::Backend`] if the backend rejects the limit.
    pub fn set_timeout(&mut self, millis: Option<u32>) -> Result<(), Error> {
        self.backend.set_timeout(millis)
    }

    /// The backend, for operations this interface does not cover. Changing
    /// its assertions directly may confuse the solver.
    pub fn backend_mut(&mut self) -> &mut B {
        &mut self.backend
    }

    /// A name not yet given to the backend, based on `base`.
    pub(super) fn fresh_name(&mut self, base: &str) -> String {
        let mut name = base.to_string();
        let mut n = 0;
        while self.names.contains(&name) {
            n += 1;
            name = format!("{base}!{n}");
        }
        self.names.insert(name.clone());
        name
    }

    /// Discard the last check's answer, closing its assumption scope.
    fn settle(&mut self) -> Result<(), Error> {
        self.status = None;
        if self.assumed.take().is_some() {
            self.backend.pop(1)?;
        }
        Ok(())
    }

    /// The `i`-th assumption indicator, declared on first use. Indicators
    /// are only constrained inside an assumption scope, so they are reused
    /// from one check to the next.
    fn indicator(&mut self, i: usize) -> Result<B::Term, Error> {
        while self.indicators.len() <= i {
            let name = self.fresh_name(&format!("ark!assume{}", self.indicators.len()));
            let bool_sort = self.backend.sort(TypFo::Bool);
            let fun = self.backend.declare(&name, &[], &bool_sort)?;
            let term = self.backend.apply(&fun, &[])?;
            self.indicators.push(term);
        }
        match self.indicators.get(i) {
            Some(t) => Ok(t.clone()),
            None => Err(Error::Backend("assumption indicator missing".into())),
        }
    }

    fn require_closed(ctx: &Context<'id>, formulas: &[Formula<'id>]) -> Result<(), Error> {
        if formulas.iter().all(|f| ctx.is_closed(*f)) {
            Ok(())
        } else {
            Err(Error::NotClosed)
        }
    }
}

impl<'id, B: Backend> Solver<'id> for SmtSolver<'id, B> {
    fn add(&mut self, ctx: &Context<'id>, formulas: &[Formula<'id>]) -> Result<(), Error> {
        Self::require_closed(ctx, formulas)?;
        self.settle()?;
        for f in formulas {
            let t = self.encode_formula(ctx, *f)?;
            self.backend.assert(&t)?;
        }
        Ok(())
    }

    fn push(&mut self) -> Result<(), Error> {
        self.settle()?;
        self.backend.push()?;
        self.depth += 1;
        Ok(())
    }

    fn pop(&mut self, n: u32) -> Result<(), Error> {
        if n > self.depth {
            return Err(Error::Pop {
                requested: n,
                depth: self.depth,
            });
        }
        self.settle()?;
        if n > 0 {
            self.backend.pop(n)?;
            self.depth -= n;
        }
        Ok(())
    }

    fn reset(&mut self) -> Result<(), Error> {
        self.status = None;
        self.assumed = None;
        self.backend.reset()?;
        self.depth = 0;
        Ok(())
    }

    /// Assumptions are passed to the backend as fresh Boolean constants
    /// `a_i`, with `a_i => assumption_i` asserted in a scope that stays open
    /// until the solver next changes (so the model and core can be read).
    fn check(
        &mut self,
        ctx: &Context<'id>,
        assumptions: &[Formula<'id>],
    ) -> Result<SatResult, Error> {
        Self::require_closed(ctx, assumptions)?;
        self.settle()?;
        let result = if assumptions.is_empty() {
            self.backend.check(&[])?
        } else {
            let mut encoded = Vec::with_capacity(assumptions.len());
            for f in assumptions {
                encoded.push(self.encode_formula(ctx, *f)?);
            }
            self.backend.push()?;
            self.assumed = Some(assumptions.to_vec());
            let mut indicators = Vec::with_capacity(assumptions.len());
            for (i, t) in encoded.iter().enumerate() {
                let a = self.indicator(i)?;
                let not_a = self.backend.op(super::Op::Not, std::slice::from_ref(&a))?;
                let guarded = self.backend.op(super::Op::Or, &[not_a, t.clone()])?;
                self.backend.assert(&guarded)?;
                indicators.push(a);
            }
            self.backend.check(&indicators)?
        };
        self.status = Some(result);
        Ok(result)
    }

    fn model(&mut self, ctx: &mut Context<'id>) -> Result<Interpretation<'id>, Error> {
        if self.status != Some(SatResult::Sat) {
            return Err(Error::NoModel);
        }
        self.decode_model(ctx)
    }

    fn unsat_core(&mut self) -> Result<Vec<Formula<'id>>, Error> {
        if self.status != Some(SatResult::Unsat) {
            return Err(Error::NoCore);
        }
        let Some(assumed) = &self.assumed else {
            return Ok(Vec::new());
        };
        let core = self.backend.unsat_core()?;
        Ok(assumed
            .iter()
            .zip(&self.indicators)
            .filter(|(_, a)| core.contains(a))
            .map(|(f, _)| *f)
            .collect())
    }

    fn reason_unknown(&mut self) -> Option<String> {
        if self.status == Some(SatResult::Unknown) {
            self.backend.reason_unknown()
        } else {
            None
        }
    }
}

/// Scopes: sequences of binder types, from the outermost binder in, as a
/// tree of interned identifiers. Scope 0 is the empty scope.
#[derive(Debug)]
pub(super) struct Scopes {
    /// For each scope but the empty one, its enclosing scope and innermost
    /// binder type; index `i` describes scope `i + 1`.
    parents: Vec<(u32, TypFo)>,
    /// The identifier of each non-empty scope, by enclosing scope and
    /// innermost binder type.
    ids: HashMap<(u32, TypFo), u32>,
    /// The number of binders in each scope; index `i` is scope `i`.
    depths: Vec<u32>,
}

impl Default for Scopes {
    fn default() -> Self {
        Self {
            parents: Vec::new(),
            ids: HashMap::new(),
            depths: vec![0],
        }
    }
}

impl Scopes {
    /// The scope inside a binder of type `typ` in `scope`.
    pub(super) fn enter(&mut self, scope: u32, typ: TypFo) -> u32 {
        if let Some(id) = self.ids.get(&(scope, typ)) {
            return *id;
        }
        let depth = self.depth(scope) + 1;
        self.parents.push((scope, typ));
        self.depths.push(depth);
        let id = u32::try_from(self.parents.len()).unwrap_or(u32::MAX);
        self.ids.insert((scope, typ), id);
        id
    }

    /// The number of binders in `scope`.
    pub(super) fn depth(&self, scope: u32) -> u32 {
        self.depths.get(scope as usize).copied().unwrap_or(0)
    }

    /// The binder `index` binders out from the inside of `scope`: its level
    /// (the number of binders around it) and type, or `None` if `scope` has
    /// at most `index` binders.
    pub(super) fn binder(&self, mut scope: u32, index: u32) -> Option<(u32, TypFo)> {
        for _ in 0..index {
            scope = self.parents.get(scope.checked_sub(1)? as usize)?.0;
        }
        let (_, typ) = self.parents.get(scope.checked_sub(1)? as usize)?;
        Some((self.depth(scope) - 1, *typ))
    }
}
