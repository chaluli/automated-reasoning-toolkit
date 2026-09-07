//! Quantified Algebraic Data Types (QADT) module.
//!
//! Grounded in initial term algebra semantics $\mathcal{T}(\Omega)$, abstract decision
//! procedures with lazy splitting, and model-guided strategy improvement.

pub mod selection;
pub mod signature;
pub mod slice;
pub mod smt;

pub use selection::{
    adt_constructor_depth, select_adt, validate_adt_fragment, AdtModel, BoundarySet, ReadSetTrie,
    SelectionError,
};
pub use signature::{
    AdtSignature, CatamorphismDecl, CatamorphismKind, ConstructorDecl, SelectorDecl,
    SignatureError, TesterDecl,
};
pub use slice::{PrefixSuffixSlice, SlicedReduction};
pub use smt::{SmtLibSerializer, SmtSolverBridge, SolverKind, SolverResult, SolverStatus};
