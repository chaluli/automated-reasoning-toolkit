//! Catamorphic Prefix-Suffix Slicing and Reduction Engine.
//!
//! Grounded in the catamorphic prefix-suffix split (Suter, Dotta, Kuncak 2010; CAV 2027 draft):
//! - Structural terms are partitioned into an explicitly instantiated prefix of depth $k$
//!   (e.g., $cons(h_1, cons(h_2, \cdot))$) and an opaque suffix carrier $tail$.
//! - **The opaque suffix is never structurally unfolded during evaluation.**
//! - Properties like $length(y) \ge x \land sorted(y)$ are compiled into:
//!   1. Discrete boolean transitions over prefix heads ($h_1 \le h_2$).
//!   2. Boundary connection to suffix: $(is\_cons(tail) \implies h_k \le car(tail))$.
//!   3. Suffix delegation: $length(tail) \approx m \land m \ge 0 \land sorted(tail) \approx true$.

use crate::syntax::{AdtTerm, Context, Expr, Formula};

/// Mathematical isolation of an inductive term into an explicit prefix of depth $k$
/// and an opaque suffix.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct PrefixSuffixSlice<C> {
    /// Depth $k$ of the explicit prefix (number of unrolled constructors).
    pub prefix_depth: usize,
    /// Explicit head elements synthesized or exposed by the prefix.
    pub explicit_heads: Vec<Expr<C>>,
    /// Opaque suffix term abstracted into a target carrier; **MUST NOT be unfolded**.
    pub opaque_suffix: AdtTerm<C>,
}

impl<C> PrefixSuffixSlice<C> {
    /// Construct a new prefix-suffix slice.
    pub fn new(
        prefix_depth: usize,
        explicit_heads: Vec<Expr<C>>,
        opaque_suffix: AdtTerm<C>,
    ) -> Self {
        Self {
            prefix_depth,
            explicit_heads,
            opaque_suffix,
        }
    }
}

/// Reduction result containing the prefix boolean formula and suffix carrier constraints.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SlicedReduction<C> {
    /// The compiled prefix-suffix slice.
    pub slice: PrefixSuffixSlice<C>,
    /// Transition constraints over explicit prefix heads (e.g. $h_1 \le h_2$).
    pub prefix_constraint: Formula<C>,
    /// Catamorphic suffix carrier constraints in background theories ($T_{\mathbb{Z}}, T_{\text{Bool}}$).
    pub suffix_carrier_constraint: Formula<C>,
}

impl<C> SlicedReduction<C> {
    /// Assemble the complete equisatisfiable formula: $\varphi_{\text{prefix}} \land \varphi_{\text{suffix}}$.
    pub fn into_formula(self, ctx: &mut Context<C>) -> Formula<C> {
        ctx.mk_and(&[self.prefix_constraint, self.suffix_carrier_constraint])
    }
}
