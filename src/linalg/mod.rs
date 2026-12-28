//! Linear algebra.
//!
//! - [`Vector`] and [`Matrix`]: sparse vectors and matrices over a ring,
//!   indexed by [`Dim`].
//! - Solvers over the rationals: [`solve`], [`nullspace`],
//!   [`intersect_rowspace`], [`pushout`], [`divide_left`], [`divide_right`]
//!   and [`jordan_chain`].
//! - [`VectorSpace`]: subspaces of the rational vector space.
//! - [`affine`]: conversion between affine arithmetic terms and vectors.

pub mod affine;
mod matrix;
mod solve;
#[cfg(test)]
pub(crate) mod testing;
mod vector;
mod vector_space;

use std::collections::BTreeSet;
use std::fmt;

pub use matrix::Matrix;
pub use solve::{
    divide_left, divide_right, intersect_rowspace, jordan_chain, nullspace, pushout, solve,
};
pub use vector::Vector;
pub use vector_space::VectorSpace;

use crate::num::{QQ, ZZ};

/// A dimension: the index of a vector coordinate, or of a matrix row or
/// column. Dimensions may be negative.
#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Default)]
pub struct Dim(pub i64);

impl Dim {
    /// The dimension for position `i` of a sequence (a row number, a basis
    /// index, ...).
    ///
    /// Assumes `i < 2^63`, which holds for any position a computation can
    /// reach: counting to 2^63 takes centuries.
    pub(crate) fn of_index(i: usize) -> Self {
        #[expect(
            clippy::expect_used,
            reason = "no sequence has 2^63 elements: producing them takes centuries"
        )]
        Self(i64::try_from(i).expect("Dim: sequence longer than 2^63 elements"))
    }

    /// `2d` (if `!odd`) or `2d + 1` (if `odd`): where `d` goes when two
    /// families of dimensions are interlaced. `None` unless
    /// `-2^62 <= d < 2^62`.
    pub(crate) fn interlaced(self, odd: bool) -> Option<Self> {
        self.0
            .checked_mul(2)
            .and_then(|x| x.checked_add(i64::from(odd)))
            .map(Self)
    }

    /// A dimension not in `used`: the one after the largest if there is
    /// one, otherwise the one before the smallest, otherwise any gap.
    pub(crate) fn unused(used: &BTreeSet<Dim>) -> Self {
        let (Some(&min), Some(&max)) = (used.first(), used.last()) else {
            return Self(0);
        };
        if let Some(next) = max.0.checked_add(1) {
            return Self(next);
        }
        if let Some(prev) = min.0.checked_sub(1) {
            return Self(prev);
        }
        let gap = used
            .iter()
            .zip(used.iter().skip(1))
            .find(|(a, b)| a.0 + 1 != b.0)
            .map(|(a, _)| Self(a.0 + 1));
        #[expect(
            clippy::expect_used,
            reason = "a set of all 2^64 dimensions does not fit in memory"
        )]
        gap.expect("Dim: every dimension is used")
    }
}

impl From<i64> for Dim {
    fn from(d: i64) -> Self {
        Self(d)
    }
}

impl fmt::Debug for Dim {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}", self.0)
    }
}

impl fmt::Display for Dim {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}", self.0)
    }
}

/// A sparse vector with integer entries.
pub type ZZVector = Vector<ZZ>;

/// A sparse vector with rational entries.
pub type QQVector = Vector<QQ>;

/// A sparse matrix with rational entries.
pub type QQMatrix = Matrix<QQ>;
