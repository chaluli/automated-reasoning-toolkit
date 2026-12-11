//! Subspaces of the rational vector space.

use std::collections::VecDeque;

use super::{intersect_rowspace, solve, Dim, QQMatrix, QQVector};
use crate::num::{QQ, ZZ};

/// A subspace of the rational vector space, represented by a basis.
///
/// The basis is always linearly independent. Equality (`==`) is equality of
/// subspaces, regardless of which basis represents them.
#[derive(Clone, Debug, Default)]
pub struct VectorSpace {
    basis: Vec<QQVector>,
}

impl VectorSpace {
    /// The zero-dimensional space `{0}`.
    pub fn zero() -> Self {
        Self::default()
    }

    /// The span of `vectors`.
    pub fn span<I: IntoIterator<Item = QQVector>>(vectors: I) -> Self {
        let mut space = Self::zero();
        for v in vectors {
            if !space.contains(&v) {
                space.basis.push(v);
            }
        }
        space
    }

    /// The span of the standard basis vectors `e_0, ..., e_{n-1}`.
    ///
    /// # Panics
    ///
    /// Panics if `n` exceeds 2^31.
    pub fn standard(n: usize) -> Self {
        Self {
            basis: (0..n)
                .map(|i| QQVector::of_term(Dim::of_index(i), QQ::one()))
                .collect(),
        }
    }

    /// The rowspace of `m`.
    pub fn of_matrix(m: &QQMatrix) -> Self {
        Self::span(m.rows_iter().map(|(_, r)| r.clone()))
    }

    /// The basis vectors.
    pub fn basis(&self) -> &[QQVector] {
        &self.basis
    }

    /// The basis vectors, by value.
    pub fn into_basis(self) -> Vec<QQVector> {
        self.basis
    }

    /// The matrix whose rows are the basis vectors, in order.
    pub fn to_matrix(&self) -> QQMatrix {
        QQMatrix::of_rows(self.basis.iter().cloned())
    }

    /// The dimension of the space (the size of its basis).
    pub fn dimension(&self) -> usize {
        self.basis.len()
    }

    /// Is this the zero-dimensional space `{0}`?
    pub fn is_zero(&self) -> bool {
        self.basis.is_empty()
    }

    /// Is `v` in the space?
    pub fn contains(&self, v: &QQVector) -> bool {
        // v is a combination of the basis iff (basis as columns) * c = v.
        solve(&self.to_matrix().transpose(), v).is_some()
    }

    /// Is every vector of `self` in `other`?
    pub fn is_subspace_of(&self, other: &Self) -> bool {
        self.basis.iter().all(|v| other.contains(v))
    }

    /// The sum `U + V`: the smallest space containing both.
    pub fn sum(&self, other: &Self) -> Self {
        let mut result = other.clone();
        for v in &self.basis {
            if !result.contains(v) {
                result.basis.push(v.clone());
            }
        }
        result
    }

    /// The intersection `U ∩ V`.
    pub fn intersect(&self, other: &Self) -> Self {
        let mu = self.to_matrix();
        let (c, _) = intersect_rowspace(&mu, &other.to_matrix());
        // The rows of C*U are a basis of the intersection.
        Self {
            basis: (&c * &mu).rows_iter().map(|(_, r)| r.clone()).collect(),
        }
    }

    /// A complement of `U ∩ V` in `U`: a subspace `W ⊆ U` with `W ∩ V = 0`
    /// and `W + V = U + V`. Its basis is drawn from the basis of `self`.
    pub fn diff(&self, other: &Self) -> Self {
        let mut result = Self::zero();
        for v in &self.basis {
            if !result.sum(other).contains(v) {
                result.basis.push(v.clone());
            }
        }
        result
    }

    /// The same space with its basis in reduced echelon form: every basis
    /// vector has a pivot coordinate whose coefficient is 1 and which is 0 in
    /// every other basis vector.
    pub fn reduced(&self) -> Self {
        let mut xs: Vec<QQVector> = Vec::new();
        let mut ys: VecDeque<QQVector> = self.basis.iter().cloned().collect();
        while let Some(y) = ys.pop_front() {
            let Some((dim, _)) = y.min_support() else {
                continue;
            };
            let (coeff, rest) = y.pivot(dim);
            let mut normalized = rest.scalar_mul(&coeff.inverse());
            normalized.add_term(dim, QQ::one());
            for x in xs.iter_mut().chain(ys.iter_mut()) {
                let c = -x.coeff(dim);
                x.add_scaled(&c, &normalized);
            }
            xs.push(normalized);
        }
        Self { basis: xs }
    }

    /// The same space with each basis vector scaled by the least common
    /// multiple of its denominators, so that every coordinate is an integer.
    pub fn scale_integer(&self) -> Self {
        let basis = self
            .basis
            .iter()
            .map(|v| {
                let common = v
                    .iter()
                    .fold(ZZ::one(), |acc, (_, c)| acc.lcm(&c.denominator()));
                v.scalar_mul(&QQ::of_zz(&common))
            })
            .collect();
        Self { basis }
    }
}

/// Equality of subspaces.
impl PartialEq for VectorSpace {
    fn eq(&self, other: &Self) -> bool {
        self.dimension() == other.dimension() && self.is_subspace_of(other)
    }
}

impl Eq for VectorSpace {}

/// The span of the collected vectors.
impl FromIterator<QQVector> for VectorSpace {
    fn from_iter<I: IntoIterator<Item = QQVector>>(iter: I) -> Self {
        Self::span(iter)
    }
}

#[cfg(test)]
mod properties {
    use proptest::prelude::*;

    use super::*;
    use crate::linalg::testing::{independent, small_vector, subspace};
    use crate::num::testing::small_qq;

    /// `sum_i coeffs_i * vs_i`.
    fn combination(coeffs: &[QQ], vs: &[QQVector]) -> QQVector {
        let mut acc = QQVector::zero();
        for (c, v) in coeffs.iter().zip(vs) {
            acc.add_scaled(c, v);
        }
        acc
    }

    proptest! {
        /// `contains` is sound and complete: linear combinations of the basis
        /// are members, and a vector outside every basis vector's support is
        /// not (unless zero).
        #[test]
        fn contains_spec(u in subspace(), coeffs in prop::collection::vec(small_qq(), 4), k in small_qq()) {
            prop_assert!(u.contains(&combination(&coeffs, u.basis())));
            let outside = QQVector::of_term(Dim(9), k.clone());
            prop_assert_eq!(u.contains(&outside), k.is_zero());
        }

        /// `span` is a basis of the space spanned by its input.
        #[test]
        fn span_spec(vectors in prop::collection::vec(small_vector(), 0..5)) {
            let u = VectorSpace::span(vectors.clone());
            prop_assert!(independent(u.basis()));
            prop_assert!(vectors.iter().all(|v| u.contains(v)));
            prop_assert!(u.basis().iter().all(|v| vectors.contains(v)));
            prop_assert_eq!(u.dimension(), u.basis().len());
            prop_assert_eq!(u.is_zero(), u.basis().is_empty());
            prop_assert_eq!(&VectorSpace::of_matrix(&u.to_matrix()), &u);
            prop_assert_eq!(&vectors.into_iter().collect::<VectorSpace>(), &u);
        }

        /// `==` is equality of subspaces, whatever the basis.
        #[test]
        fn equality_is_subspace_equality(u in subspace(), v in subspace(), k in small_qq()) {
            prop_assert_eq!(u == v, u.is_subspace_of(&v) && v.is_subspace_of(&u));
            if !k.is_zero() {
                let rescaled = VectorSpace::span(u.basis().iter().map(|x| x.scalar_mul(&k)));
                prop_assert_eq!(&rescaled, &u);
            }
        }

        #[test]
        fn sum_intersect_diff_spec(u in subspace(), v in subspace()) {
            let s = u.sum(&v);
            prop_assert!(independent(s.basis()));
            prop_assert!(u.is_subspace_of(&s) && v.is_subspace_of(&s));
            let uv = VectorSpace::span(u.basis().iter().chain(v.basis()).cloned());
            prop_assert!(s.is_subspace_of(&uv));

            let i = u.intersect(&v);
            prop_assert!(independent(i.basis()));
            prop_assert!(i.is_subspace_of(&u) && i.is_subspace_of(&v));
            prop_assert_eq!(i.dimension() + s.dimension(), u.dimension() + v.dimension());

            // diff(U, V): a complement of U ∩ V in U, drawn from u's basis.
            let w = u.diff(&v);
            prop_assert!(independent(w.basis()));
            prop_assert!(w.basis().iter().all(|x| u.basis().contains(x)));
            prop_assert!(w.intersect(&v).is_zero());
            prop_assert_eq!(&w.sum(&v), &s);
        }

        /// The reduced basis spans the same space and is in reduced form.
        #[test]
        fn reduced_spec(u in subspace()) {
            let r = u.reduced();
            prop_assert_eq!(&r, &u);
            prop_assert!(independent(r.basis()));
            for (i, x) in r.basis().iter().enumerate() {
                let has_pivot = x.iter().any(|(d, c)| {
                    *c == QQ::one()
                        && r.basis().iter().enumerate().all(|(j, y)| i == j || y.coeff(d).is_zero())
                });
                prop_assert!(has_pivot);
            }
        }

        /// Each vector is scaled to integer coordinates by a nonzero factor.
        #[test]
        fn scale_integer_spec(u in subspace()) {
            let scaled = u.scale_integer();
            prop_assert_eq!(scaled.dimension(), u.dimension());
            for (s, b) in scaled.basis().iter().zip(u.basis()) {
                prop_assert!(s.iter().all(|(_, c)| c.is_integer()));
                let Some((d, c)) = b.min_support() else { continue };
                let factor = s.coeff(d) / c;
                prop_assert!(!factor.is_zero());
                prop_assert_eq!(s, &b.scalar_mul(&factor));
            }
        }

        #[test]
        fn standard_spec(n in 0_usize..6) {
            let e = VectorSpace::standard(n);
            prop_assert_eq!(e.dimension(), n);
            for (i, v) in (0..).zip(e.basis()) {
                prop_assert_eq!(v, &QQVector::of_term(Dim(i), QQ::one()));
            }
            prop_assert!(VectorSpace::zero().is_zero());
        }
    }
}
