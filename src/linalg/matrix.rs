//! Sparse matrices over a ring, stored as a map from row index to sparse
//! row vector. Only nonzero rows are stored.

use std::collections::btree_map::Entry;
use std::collections::{BTreeMap, BTreeSet};
use std::fmt;
use std::ops::{Add, AddAssign, Mul, Neg, Sub, SubAssign};

use super::{Dim, Vector};
use crate::algebra::Ring;

/// A sparse matrix with coefficients drawn from a ring, with rows and
/// columns indexed by [`Dim`].
///
/// `+`, `-`, unary `-` and matrix product `*` are implemented for owned and
/// borrowed operands; the owned forms and `+=` / `-=` reuse the left
/// operand's storage.
#[derive(Clone, PartialEq, Eq, Hash)]
pub struct Matrix<R> {
    rows: BTreeMap<Dim, Vector<R>>,
}

impl<R: fmt::Debug> fmt::Debug for Matrix<R> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_map().entries(self.rows.iter()).finish()
    }
}

impl<R: Ring> Default for Matrix<R> {
    fn default() -> Self {
        Self::zero()
    }
}

impl<R: Ring> Matrix<R> {
    /// The all-zero matrix.
    pub fn zero() -> Self {
        Self {
            rows: BTreeMap::new(),
        }
    }

    /// Is every entry zero (no row is stored)?
    pub fn is_zero(&self) -> bool {
        self.rows.is_empty()
    }

    /// The identity matrix restricted to the given diagonal positions.
    pub fn identity<I: IntoIterator<Item = Dim>>(dims: I) -> Self {
        let mut m = Self::zero();
        for d in dims {
            m.add_entry(d, d, R::one());
        }
        m
    }

    /// Row `i` (zero vector if absent).
    pub fn row(&self, i: Dim) -> Vector<R> {
        self.rows.get(&i).cloned().unwrap_or_else(Vector::zero)
    }

    /// Column `j` as a vector indexed by row position.
    pub fn column(&self, j: Dim) -> Vector<R> {
        self.rows
            .iter()
            .map(|(i, row)| (*i, row.coeff(j)))
            .collect()
    }

    /// Iterate `(i, &row)` for each nonzero row in ascending row order.
    pub fn rows_iter(&self) -> impl Iterator<Item = (Dim, &Vector<R>)> + '_ {
        self.rows.iter().map(|(i, r)| (*i, r))
    }

    /// The smallest-row-index nonzero row, or `None`.
    pub fn min_row(&self) -> Option<(Dim, &Vector<R>)> {
        self.rows.iter().next().map(|(i, r)| (*i, r))
    }

    /// `(i,j)` entry (zero if absent).
    pub fn entry(&self, i: Dim, j: Dim) -> R {
        match self.rows.get(&i) {
            Some(row) => row.coeff(j),
            None => R::zero(),
        }
    }

    /// Iterate `(i, j, &coeff)` for every nonzero entry.
    pub fn entries(&self) -> impl Iterator<Item = (Dim, Dim, &R)> + '_ {
        self.rows
            .iter()
            .flat_map(|(i, row)| row.iter().map(move |(j, v)| (*i, j, v)))
    }

    /// Set of row indices with a nonzero row.
    pub fn row_set(&self) -> BTreeSet<Dim> {
        self.rows.keys().copied().collect()
    }

    /// Set of column indices with at least one nonzero entry.
    pub fn column_set(&self) -> BTreeSet<Dim> {
        self.rows
            .values()
            .flat_map(|row| row.iter().map(|(j, _)| j))
            .collect()
    }

    /// The number of nonzero rows.
    pub fn nb_rows(&self) -> usize {
        self.rows.len()
    }

    /// The number of columns with a nonzero entry (the size of
    /// [`Matrix::column_set`]).
    pub fn nb_columns(&self) -> usize {
        self.column_set().len()
    }

    /// `k * self`.
    pub fn scalar_mul(&self, k: &R) -> Self {
        let rows = self
            .rows
            .iter()
            .filter_map(|(i, row)| {
                let scaled = row.scalar_mul(k);
                (!scaled.is_zero()).then_some((*i, scaled))
            })
            .collect();
        Self { rows }
    }

    /// Transpose.
    pub fn transpose(&self) -> Self {
        let mut t = Self::zero();
        for (i, j, k) in self.entries() {
            t.add_entry(j, i, k.clone());
        }
        t
    }

    /// Add `v` (as a row vector) to row `i`.
    pub fn add_row(&mut self, i: Dim, v: Vector<R>) {
        if v.is_zero() {
            return;
        }
        match self.rows.entry(i) {
            Entry::Occupied(mut o) => {
                *o.get_mut() += &v;
                if o.get().is_zero() {
                    o.remove();
                }
            }
            Entry::Vacant(slot) => {
                slot.insert(v);
            }
        }
    }

    /// Add `v` (as a column vector) to column `j`.
    pub fn add_column(&mut self, j: Dim, v: Vector<R>) {
        for (i, coeff) in v {
            self.add_entry(i, j, coeff);
        }
    }

    /// Add `k` to entry `(i, j)`.
    pub fn add_entry(&mut self, i: Dim, j: Dim, k: R) {
        let row = self.rows.entry(i).or_insert_with(Vector::zero);
        row.add_term(j, k);
        if row.is_zero() {
            self.rows.remove(&i);
        }
    }

    /// Remove row `i`. Returns the removed row (zero if absent) and the rest.
    pub fn pivot(mut self, i: Dim) -> (Vector<R>, Self) {
        let row = self.rows.remove(&i).unwrap_or_else(Vector::zero);
        (row, self)
    }

    /// Remove column `j`. Returns the removed column (as a vector indexed by
    /// row) and the matrix with that column cleared.
    pub fn pivot_column(self, j: Dim) -> (Vector<R>, Self) {
        let mut col = Vector::zero();
        let mut rows = BTreeMap::new();
        for (i, row) in self.rows {
            let (entry, rest) = row.pivot(j);
            col.add_term(i, entry);
            if !rest.is_zero() {
                rows.insert(i, rest);
            }
        }
        (col, Self { rows })
    }

    /// Apply `f` to each row, dropping rows that become zero.
    pub fn map_rows<F>(self, mut f: F) -> Self
    where
        F: FnMut(Vector<R>) -> Vector<R>,
    {
        let rows = self
            .rows
            .into_iter()
            .filter_map(|(i, r)| {
                let r = f(r);
                (!r.is_zero()).then_some((i, r))
            })
            .collect();
        Self { rows }
    }

    /// `self * v`, treating `v` as a column vector.
    pub fn vector_right_mul(&self, v: &Vector<R>) -> Vector<R> {
        self.rows.iter().map(|(i, row)| (*i, row.dot(v))).collect()
    }

    /// `v^T * self`, treating `v` as a column vector.
    pub fn vector_left_mul(&self, v: &Vector<R>) -> Vector<R> {
        let mut result = Vector::zero();
        for (i, scalar) in v.iter() {
            if let Some(row) = self.rows.get(&i) {
                result.add_scaled(scalar, row);
            }
        }
        result
    }

    /// Build a matrix from a dense row-major representation.
    pub fn of_dense(rows: &[Vec<R>]) -> Self {
        Self::of_rows(rows.iter().map(|row| {
            row.iter()
                .enumerate()
                .map(|(j, entry)| (Dim::of_index(j), entry.clone()))
                .collect()
        }))
    }

    /// Materialise this sparse matrix as a dense `rows`-by-`cols` array.
    /// Entries outside the stored support are filled with zero.
    pub fn dense_of(&self, rows: usize, cols: usize) -> Vec<Vec<R>> {
        (0..rows)
            .map(|i| {
                (0..cols)
                    .map(|j| self.entry(Dim::of_index(i), Dim::of_index(j)))
                    .collect()
            })
            .collect()
    }

    /// Build a matrix whose `i`-th row is the `i`-th element of `rows`.
    pub fn of_rows<I: IntoIterator<Item = Vector<R>>>(rows: I) -> Self {
        let mut m = Self::zero();
        for (i, v) in rows.into_iter().enumerate() {
            m.add_row(Dim::of_index(i), v);
        }
        m
    }

    /// Matrix exponentiation by a non-negative integer power. The exponent
    /// zero produces the identity matrix restricted to the dimensions that
    /// appear in `self`'s row or column support.
    pub fn pow(&self, n: u32) -> Self {
        let dims: BTreeSet<Dim> = self.row_set().union(&self.column_set()).copied().collect();
        let mut result = Self::identity(dims);
        let mut base = self.clone();
        let mut k = n;
        while k > 0 {
            if k & 1 == 1 {
                result = &result * &base;
            }
            k >>= 1;
            if k > 0 {
                base = &base * &base;
            }
        }
        result
    }

    /// Combine two matrices column-wise: `self`'s column `j` becomes column
    /// `2j` and `other`'s column `j` becomes column `2j + 1`.
    ///
    /// Returns `None` if a column `j` of either matrix is outside
    /// `-2^62 <= j < 2^62`, so that `2j + 1` would not fit in a [`Dim`].
    pub fn interlace_columns(&self, other: &Self) -> Option<Self> {
        let row_keys: BTreeSet<Dim> = self.rows.keys().chain(other.rows.keys()).copied().collect();
        let mut m = Self::zero();
        for i in row_keys {
            m.add_row(i, self.row(i).interlace(&other.row(i))?);
        }
        Some(m)
    }
}

// ---------------------------------------------------------------------------
// Operators
// ---------------------------------------------------------------------------

impl<R: Ring> AddAssign<&Matrix<R>> for Matrix<R> {
    fn add_assign(&mut self, rhs: &Matrix<R>) {
        for (i, row) in &rhs.rows {
            self.add_row(*i, row.clone());
        }
    }
}

impl<R: Ring> SubAssign<&Matrix<R>> for Matrix<R> {
    fn sub_assign(&mut self, rhs: &Matrix<R>) {
        for (i, row) in &rhs.rows {
            self.add_row(*i, -row);
        }
    }
}

impl<R: Ring> Add<&Matrix<R>> for Matrix<R> {
    type Output = Matrix<R>;
    fn add(mut self, rhs: &Matrix<R>) -> Matrix<R> {
        self += rhs;
        self
    }
}

impl<R: Ring> Add for &Matrix<R> {
    type Output = Matrix<R>;
    fn add(self, rhs: &Matrix<R>) -> Matrix<R> {
        self.clone() + rhs
    }
}

impl<R: Ring> Sub<&Matrix<R>> for Matrix<R> {
    type Output = Matrix<R>;
    fn sub(mut self, rhs: &Matrix<R>) -> Matrix<R> {
        self -= rhs;
        self
    }
}

impl<R: Ring> Sub for &Matrix<R> {
    type Output = Matrix<R>;
    fn sub(self, rhs: &Matrix<R>) -> Matrix<R> {
        self.clone() - rhs
    }
}

impl<R: Ring> Add for Matrix<R> {
    type Output = Matrix<R>;
    fn add(self, rhs: Matrix<R>) -> Matrix<R> {
        self + &rhs
    }
}

impl<R: Ring> Add<Matrix<R>> for &Matrix<R> {
    type Output = Matrix<R>;
    fn add(self, rhs: Matrix<R>) -> Matrix<R> {
        rhs + self
    }
}

impl<R: Ring> Sub for Matrix<R> {
    type Output = Matrix<R>;
    fn sub(self, rhs: Matrix<R>) -> Matrix<R> {
        self - &rhs
    }
}

impl<R: Ring> Sub<Matrix<R>> for &Matrix<R> {
    type Output = Matrix<R>;
    fn sub(self, rhs: Matrix<R>) -> Matrix<R> {
        -rhs + self
    }
}

impl<R: Ring> Neg for Matrix<R> {
    type Output = Matrix<R>;
    fn neg(self) -> Matrix<R> {
        self.map_rows(|r| -r)
    }
}

impl<R: Ring> Neg for &Matrix<R> {
    type Output = Matrix<R>;
    fn neg(self) -> Matrix<R> {
        -self.clone()
    }
}

/// Matrix product.
impl<R: Ring> Mul for &Matrix<R> {
    type Output = Matrix<R>;
    fn mul(self, rhs: &Matrix<R>) -> Matrix<R> {
        let rows = self
            .rows
            .iter()
            .filter_map(|(i, row)| {
                // Row i of the product is sum_k a_ik * (row k of rhs).
                let out = rhs.vector_left_mul(row);
                (!out.is_zero()).then_some((*i, out))
            })
            .collect();
        Matrix { rows }
    }
}

impl<R: Ring> Mul for Matrix<R> {
    type Output = Matrix<R>;
    fn mul(self, rhs: Matrix<R>) -> Matrix<R> {
        &self * &rhs
    }
}

impl<R: Ring> Mul<&Matrix<R>> for Matrix<R> {
    type Output = Matrix<R>;
    fn mul(self, rhs: &Matrix<R>) -> Matrix<R> {
        &self * rhs
    }
}

impl<R: Ring> Mul<Matrix<R>> for &Matrix<R> {
    type Output = Matrix<R>;
    fn mul(self, rhs: Matrix<R>) -> Matrix<R> {
        self * &rhs
    }
}

impl<R: Ring + fmt::Display> fmt::Display for Matrix<R> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        if self.is_zero() {
            return write!(f, "0");
        }
        let cols = self.column_set();
        for (i, row) in &self.rows {
            write!(f, "row {i}: [")?;
            let mut first = true;
            for j in &cols {
                if !first {
                    write!(f, ", ")?;
                }
                first = false;
                write!(f, "{}", row.coeff(*j))?;
            }
            writeln!(f, "]")?;
        }
        Ok(())
    }
}

#[cfg(test)]
mod properties {
    //! Matrices are specified as functions `(Dim, Dim) -> R`; every operation
    //! is checked pointwise against that model.

    use proptest::prelude::*;

    use super::*;
    use crate::linalg::testing::{dim, matrix, matrix_in, vector};
    use crate::linalg::{QQMatrix, QQVector};
    use crate::num::testing::{qq, small_qq};
    use crate::num::QQ;

    /// A window of dimensions containing every generated matrix's rows and
    /// columns (`-2..4`), including after interlacing columns.
    fn mwindow() -> impl Iterator<Item = Dim> + Clone {
        (-3..9).map(Dim)
    }

    proptest! {
        /// Equality, rows, columns, supports and entry iteration agree with the
        /// function model.
        #[test]
        fn matrix_accessors_agree(a in matrix(), b in matrix()) {
            let grid = || mwindow().flat_map(|i| mwindow().map(move |j| (i, j)));
            prop_assert_eq!(a == b, grid().all(|(i, j)| a.entry(i, j) == b.entry(i, j)));
            prop_assert_eq!(a.is_zero(), grid().all(|(i, j)| a.entry(i, j).is_zero()));
            for (i, j) in grid() {
                prop_assert_eq!(a.row(i).coeff(j), a.entry(i, j));
                prop_assert_eq!(a.column(j).coeff(i), a.entry(i, j));
            }
            let entries: Vec<(Dim, Dim, QQ)> = grid()
                .filter(|(i, j)| !a.entry(*i, *j).is_zero())
                .map(|(i, j)| (i, j, a.entry(i, j)))
                .collect();
            prop_assert_eq!(&a.entries().map(|(i, j, k)| (i, j, k.clone())).collect::<Vec<_>>(), &entries);
            let rows: BTreeSet<Dim> = entries.iter().map(|(i, _, _)| *i).collect();
            let cols: BTreeSet<Dim> = entries.iter().map(|(_, j, _)| *j).collect();
            prop_assert_eq!(&a.rows_iter().map(|(i, _)| i).collect::<BTreeSet<_>>(), &rows);
            prop_assert_eq!(a.min_row().map(|(i, _)| i), rows.first().copied());
            prop_assert_eq!(a.nb_rows(), rows.len());
            prop_assert_eq!(a.nb_columns(), cols.len());
            prop_assert_eq!(a.row_set(), rows);
            prop_assert_eq!(a.column_set(), cols);
        }

        #[test]
        fn matrix_pointwise_operations(
            a in matrix(), b in matrix(), k in qq(), v in vector(),
            i in dim(-2..4), j in dim(-2..4),
        ) {
            let (sum_ab, diff_ab, neg, scaled, t) =
                (&a + &b, &a - &b, -&a, a.scalar_mul(&k), a.transpose());
            prop_assert_eq!(&(a.clone() + &b), &sum_ab);
            prop_assert_eq!(&(a.clone() - &b), &diff_ab);
            prop_assert_eq!(&(a.clone() + b.clone()), &sum_ab);
            prop_assert_eq!(&(&a + b.clone()), &sum_ab);
            prop_assert_eq!(&(a.clone() - b.clone()), &diff_ab);
            prop_assert_eq!(&(&a - b.clone()), &diff_ab);
            prop_assert_eq!(&-a.clone(), &neg);
            let mut acc = a.clone();
            acc += &b;
            prop_assert_eq!(&acc, &sum_ab);
            acc -= &b;
            prop_assert_eq!(&acc, &a);
            let mut with_entry = a.clone();
            with_entry.add_entry(i, j, k.clone());
            let mut with_row = a.clone();
            with_row.add_row(i, v.clone());
            let mut with_col = a.clone();
            with_col.add_column(j, v.clone());
            for r in mwindow() {
                for c in mwindow() {
                    let e = a.entry(r, c);
                    prop_assert_eq!(sum_ab.entry(r, c), &e + b.entry(r, c));
                    prop_assert_eq!(diff_ab.entry(r, c), &e - b.entry(r, c));
                    prop_assert_eq!(neg.entry(r, c), -&e);
                    prop_assert_eq!(scaled.entry(r, c), &k * &e);
                    prop_assert_eq!(t.entry(c, r), e.clone());
                    let de = if (r, c) == (i, j) { k.clone() } else { QQ::zero() };
                    prop_assert_eq!(with_entry.entry(r, c), &e + de);
                    let dr = if r == i { v.coeff(c) } else { QQ::zero() };
                    prop_assert_eq!(with_row.entry(r, c), &e + dr);
                    let dc = if c == j { v.coeff(r) } else { QQ::zero() };
                    prop_assert_eq!(with_col.entry(r, c), &e + dc);
                }
            }
        }

        #[test]
        fn matrix_pivots(a in matrix(), i in dim(-2..4), j in dim(-2..4)) {
            let (row, rest) = a.clone().pivot(i);
            prop_assert_eq!(row, a.row(i));
            prop_assert_eq!(rest.row(i), QQVector::zero());
            let mut restored = rest;
            restored.add_row(i, a.row(i));
            prop_assert_eq!(&restored, &a);
            let (col, rest) = a.clone().pivot_column(j);
            prop_assert_eq!(col, a.column(j));
            prop_assert_eq!(rest.column(j), QQVector::zero());
            let mut restored = rest;
            restored.add_column(j, a.column(j));
            prop_assert_eq!(restored, a);
        }

        #[test]
        fn matrix_map_rows(a in matrix(), k in qq()) {
            let mapped = a.clone().map_rows(|r| r.scalar_mul(&k));
            prop_assert_eq!(mapped, a.scalar_mul(&k));
        }

        #[test]
        fn matrix_multiplication(a in matrix(), b in matrix(), c in matrix(), v in vector()) {
            let ab = &a * &b;
            prop_assert_eq!(&(a.clone() * b.clone()), &ab);
            prop_assert_eq!(&(a.clone() * &b), &ab);
            prop_assert_eq!(&(&a * b.clone()), &ab);
            for i in mwindow() {
                for j in mwindow() {
                    prop_assert_eq!(ab.entry(i, j), mwindow().map(|k| a.entry(i, k) * b.entry(k, j)).sum::<QQ>());
                }
            }
            prop_assert_eq!(&ab * &c, &a * &(&b * &c));
            prop_assert_eq!(&a * &(&b + &c), &ab + &(&a * &c));
            prop_assert_eq!(ab.transpose(), &b.transpose() * &a.transpose());
            let id = QQMatrix::identity(mwindow());
            prop_assert_eq!(&(&a * &id), &a);
            prop_assert_eq!(&(&id * &a), &a);
            for i in mwindow() {
                prop_assert_eq!(a.vector_right_mul(&v).coeff(i), mwindow().map(|j| a.entry(i, j) * v.coeff(j)).sum::<QQ>());
                prop_assert_eq!(a.vector_left_mul(&v).coeff(i), mwindow().map(|j| v.coeff(j) * a.entry(j, i)).sum::<QQ>());
            }
        }

        /// `pow(n)` is `n`-fold multiplication; `pow(0)` is the identity on
        /// the dimensions in the matrix's row and column support.
        #[test]
        fn matrix_pow(a in matrix_in(0..3, 0..3, small_qq()), n in 1_u32..5) {
            let expected = (1..n).fold(a.clone(), |acc, _| &acc * &a);
            prop_assert_eq!(a.pow(n), expected);
            let support: BTreeSet<Dim> = a.row_set().union(&a.column_set()).copied().collect();
            prop_assert_eq!(a.pow(0), QQMatrix::identity(support));
        }

        #[test]
        fn matrix_dense_round_trip(rows in prop::collection::vec(prop::collection::vec(qq(), 3), 0..4)) {
            let m = QQMatrix::of_dense(&rows);
            prop_assert_eq!(m.dense_of(rows.len(), 3), rows);
        }

        #[test]
        fn matrix_of_rows(rows in prop::collection::vec(vector(), 0..4)) {
            let m = QQMatrix::of_rows(rows.clone());
            for (i, r) in (0..).zip(&rows) {
                prop_assert_eq!(&m.row(Dim(i)), r);
            }
            prop_assert!(m.row_set().iter().all(|i| usize::try_from(i.0).is_ok_and(|i| i < rows.len())));
        }

        #[test]
        fn matrix_interlace_columns(a in matrix(), b in matrix()) {
            let m = a.interlace_columns(&b);
            prop_assert!(m.is_some());
            let m = m.unwrap_or_default();
            for i in mwindow() {
                for j in -2..4 {
                    prop_assert_eq!(m.entry(i, Dim(2 * j)), a.entry(i, Dim(j)));
                    prop_assert_eq!(m.entry(i, Dim(2 * j + 1)), b.entry(i, Dim(j)));
                }
            }
        }
    }
}
