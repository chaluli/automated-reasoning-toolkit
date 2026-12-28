//! Logical transformations on formulas (normal forms, simplification, ...).

mod miniscope;
mod nnf;
mod prenex;
mod simplify;

pub use miniscope::miniscope;
pub use nnf::nnf;
pub use prenex::prenex;
pub use simplify::{
    eliminate_floor, eliminate_ite, flatten, partition_implicant, purify, BoundArgumentError,
};
