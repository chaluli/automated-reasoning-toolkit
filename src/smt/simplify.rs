//! Simplifications that use a solver, as in SRK's `srkSimplify`.

use super::{Error, SatResult, Solver};
use crate::syntax::{Context, Formula, FormulaView};

/// Simplify `formula` relative to the formulas asserted in `solver`, by the
/// method of Dillig, Dillig and Aiken ("Small formulas for large programs",
/// SAS 2010): each leaf (a subformula other than `&&` and `||`) is replaced
/// by `true` if the rest of the formula and the assertions imply it in its
/// position, or `false` if they contradict it, repeating until nothing
/// changes.
///
/// The result is equivalent to `formula` wherever the assertions hold. A
/// leaf the solver cannot decide (`Unknown`) is kept.
/// `formula` must be closed. The solver's assertions are unchanged on
/// success.
///
/// # Errors
///
/// Returns [`Error::NotClosed`] if `formula` has free variables, and
/// otherwise any error of the solver's [`Solver::push`], [`Solver::add`],
/// [`Solver::check`] or [`Solver::pop`]; after such an error the solver's
/// assertions are unspecified.
pub fn simplify_dda<'id>(
    ctx: &mut Context<'id>,
    solver: &mut impl Solver<'id>,
    formula: Formula<'id>,
) -> Result<Formula<'id>, Error> {
    if !ctx.is_closed(formula) {
        return Err(Error::NotClosed);
    }
    Dda { ctx, solver }.simplify(formula)
}

struct Dda<'a, 'id, S> {
    ctx: &'a mut Context<'id>,
    solver: &'a mut S,
}

impl<'id, S: Solver<'id>> Dda<'_, 'id, S> {
    fn simplify(&mut self, formula: Formula<'id>) -> Result<Formula<'id>, Error> {
        match self.ctx.view_formula(formula) {
            FormulaView::And(parts) => {
                let parts = self.simplify_parts(parts, false)?;
                Ok(self.ctx.mk_and(&parts))
            }
            FormulaView::Or(parts) => {
                let parts = self.simplify_parts(parts, true)?;
                Ok(self.ctx.mk_or(&parts))
            }
            _ => self.simplify_leaf(formula),
        }
    }

    /// Simplify each of `parts` (of a conjunction, or of a disjunction if
    /// `negate`) assuming the others (negated if `negate`), until no part
    /// changes.
    fn simplify_parts(
        &mut self,
        mut parts: Vec<Formula<'id>>,
        negate: bool,
    ) -> Result<Vec<Formula<'id>>, Error> {
        loop {
            let mut changed = false;
            for i in 0..parts.len() {
                let context: Vec<Formula<'id>> = parts
                    .iter()
                    .enumerate()
                    .filter(|&(j, _)| j != i)
                    .map(|(_, &p)| if negate { self.ctx.mk_not(p) } else { p })
                    .collect();
                let Some(&part) = parts.get(i) else { break };
                self.solver.push()?;
                self.solver.add(self.ctx, &context)?;
                let simplified = self.simplify(part);
                self.solver.pop(1)?;
                let simplified = simplified?;
                if simplified != part {
                    changed = true;
                    if let Some(slot) = parts.get_mut(i) {
                        *slot = simplified;
                    }
                }
            }
            if !changed {
                return Ok(parts);
            }
        }
    }

    fn simplify_leaf(&mut self, leaf: Formula<'id>) -> Result<Formula<'id>, Error> {
        if self.satisfiable_with(leaf)? == SatResult::Unsat {
            return Ok(self.ctx.mk_false());
        }
        let negated = self.ctx.mk_not(leaf);
        if self.satisfiable_with(negated)? == SatResult::Unsat {
            return Ok(self.ctx.mk_true());
        }
        Ok(leaf)
    }

    fn satisfiable_with(&mut self, formula: Formula<'id>) -> Result<SatResult, Error> {
        self.solver.check(self.ctx, &[formula])
    }
}

/// A subset of the literals `cube` whose conjunction implies all of `cube`
/// given the formulas asserted in `solver` (from an unsat core, so usually
/// smaller, though not necessarily minimal). If the solver answers
/// `Unknown`, `cube` itself. The literals must be closed. The solver's
/// assertions are unchanged on success.
///
/// # Errors
///
/// Returns [`Error::NotClosed`] if a literal has free variables, and
/// otherwise any error of the solver's [`Solver::push`], [`Solver::add`],
/// [`Solver::check`], [`Solver::unsat_core`] or [`Solver::pop`]; after such
/// an error the solver's assertions are unspecified.
pub fn simplify_conjunction<'id>(
    ctx: &mut Context<'id>,
    solver: &mut impl Solver<'id>,
    cube: &[Formula<'id>],
) -> Result<Vec<Formula<'id>>, Error> {
    let conjunction = ctx.mk_and(cube);
    let negation = ctx.mk_not(conjunction);
    solver.push()?;
    let core = core_implying(ctx, solver, negation, cube);
    solver.pop(1)?;
    Ok(core?.unwrap_or_else(|| cube.to_vec()))
}

/// An unsat core of `negation` with the assumptions `cube`, unless the
/// solver answers `Unknown`.
fn core_implying<'id>(
    ctx: &mut Context<'id>,
    solver: &mut impl Solver<'id>,
    negation: Formula<'id>,
    cube: &[Formula<'id>],
) -> Result<Option<Vec<Formula<'id>>>, Error> {
    solver.add(ctx, &[negation])?;
    match solver.check(ctx, cube)? {
        SatResult::Unsat => solver.unsat_core().map(Some),
        // `Sat` is impossible (the cube contradicts its negation), so only
        // `Unknown` gets here.
        SatResult::Sat | SatResult::Unknown => Ok(None),
    }
}
