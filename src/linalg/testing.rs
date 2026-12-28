//! Proptest strategies and helpers for vectors, matrices and subspaces,
//! shared by tests across the crate.

use std::ops::Range;

use proptest::prelude::*;

use super::{Dim, QQMatrix, QQVector, VectorSpace};
use crate::num::testing::{qq, small_qq};
use crate::num::QQ;

/// Dimensions in `range`.
pub(crate) fn dim(range: Range<i64>) -> impl Strategy<Value = Dim> {
    range.prop_map(Dim)
}

/// Sparse vectors with support in `dims`. Generated entries may be zero.
pub(crate) fn vector_in(
    dims: Range<i64>,
    coeff: impl Strategy<Value = QQ>,
) -> impl Strategy<Value = QQVector> {
    prop::collection::vec((dim(dims), coeff), 0..6).prop_map(|es| es.into_iter().collect())
}

/// Sparse vectors over dimensions `-3..6`, so negative dimensions (such as
/// the affine constant dimension `-1`) are covered.
pub(crate) fn vector() -> impl Strategy<Value = QQVector> {
    vector_in(-3..6, qq())
}

/// Sparse matrices with rows in `rows` and columns in `cols`.
pub(crate) fn matrix_in(
    rows: Range<i64>,
    cols: Range<i64>,
    coeff: impl Strategy<Value = QQ>,
) -> impl Strategy<Value = QQMatrix> {
    prop::collection::vec((dim(rows), dim(cols), coeff), 0..12).prop_map(|es| {
        es.into_iter().fold(QQMatrix::zero(), |mut m, (i, j, k)| {
            m.add_entry(i, j, k);
            m
        })
    })
}

pub(crate) fn matrix() -> impl Strategy<Value = QQMatrix> {
    matrix_in(-2..4, -2..4, qq())
}

/// Vectors over dimensions `0..4` with small coefficients, for tests of
/// algorithms whose cost grows quickly with coefficient size.
pub(crate) fn small_vector() -> impl Strategy<Value = QQVector> {
    vector_in(0..4, small_qq())
}

pub(crate) fn small_matrix() -> impl Strategy<Value = QQMatrix> {
    matrix_in(0..4, 0..4, small_qq())
}

/// A random subspace of the space over dimensions `0..4`.
pub(crate) fn subspace() -> impl Strategy<Value = VectorSpace> {
    prop::collection::vec(small_vector(), 0..4).prop_map(VectorSpace::span)
}

pub(crate) fn rows(m: &QQMatrix) -> Vec<QQVector> {
    m.rows_iter().map(|(_, r)| r.clone()).collect()
}

/// Dimension of the span of `vs`.
pub(crate) fn rank(vs: &[QQVector]) -> usize {
    VectorSpace::span(vs.iter().cloned()).dimension()
}

/// Are `vs` linearly independent?
pub(crate) fn independent(vs: &[QQVector]) -> bool {
    rank(vs) == vs.len()
}
