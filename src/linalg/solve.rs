//! Solvers for linear systems over the rationals.

use std::collections::BTreeSet;

use super::{Dim, QQMatrix, QQVector};
use crate::num::QQ;

/// A system of linear equations has no solution.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct NoSolution;

/// Reduce `mat` to row-echelon form by Gaussian elimination, never pivoting
/// on the right-hand-side column `b_column` (if any). Returns the
/// `(pivot_column, row)` pairs produced, in the order they were eliminated,
/// where `row` expresses the pivot variable in terms of `b_column` and the
/// non-pivot columns and pivots of later pairs: `x_pivot = row · x`.
///
/// # Errors
///
/// Returns [`NoSolution`] if a row's only nonzero entry is in `b_column`,
/// so never when `b_column` is `None` (matrices hold no zero rows).
fn row_echelon_form(
    mat: QQMatrix,
    b_column: Option<Dim>,
) -> Result<Vec<(Dim, QQVector)>, NoSolution> {
    let mut finished: Vec<(Dim, QQVector)> = Vec::new();
    let mut current = mat;
    while let Some((row_num, _)) = current.min_row() {
        let (pivot_row, rest) = current.pivot(row_num);
        current = rest;

        let column = pivot_row
            .iter()
            .find_map(|(d, _)| (Some(d) != b_column).then_some(d))
            .ok_or(NoSolution)?;

        let (cell, pivot_rest) = pivot_row.pivot(column);
        let scaled = pivot_rest.scalar_mul(&-cell.inverse());

        current = current.map_rows(|row| {
            let (coeff, mut row_rest) = row.pivot(column);
            row_rest.add_scaled(&coeff, &scaled);
            row_rest
        });

        finished.push((column, scaled));
    }
    Ok(finished)
}

/// Back-substitute through a row-echelon form, starting from `soln`.
///
/// `rr` must be the output of [`row_echelon_form`], and `soln` must be zero
/// on every pivot column of `rr` (pivot values are added, not set).
fn back_substitute(rr: &[(Dim, QQVector)], mut soln: QQVector) -> QQVector {
    for (lhs, rhs) in rr.iter().rev() {
        let prod = soln.dot(rhs);
        soln.add_term(*lhs, prod);
    }
    soln
}

/// Returns a basis of the solutions `x` to `mat · x = 0` that use only the
/// coordinates in `dimensions`; every other coordinate of `x` is 0.
///
/// Coordinates that don't appear in `mat` are unconstrained, so `dimensions`
/// keeps the result finite. Pass `mat.column_set()` to get the nullspace over
/// the columns of `mat`. Repeated entries in `dimensions` are ignored.
///
/// # Panics
///
/// Only on an internal error: elimination without a right-hand side
/// cannot fail.
pub fn nullspace(mat: &QQMatrix, dimensions: impl IntoIterator<Item = Dim>) -> Vec<QQVector> {
    let dimensions: BTreeSet<Dim> = dimensions.into_iter().collect();
    // Coordinates outside `dimensions` are fixed at 0, so their columns
    // contribute nothing to `mat · x`.
    let mat = mat.clone().map_rows(|row| {
        row.map(|d, c| {
            if dimensions.contains(&d) {
                c
            } else {
                QQ::zero()
            }
        })
    });
    #[expect(
        clippy::expect_used,
        reason = "elimination fails only on a right-hand-side column, and there is none"
    )]
    let rr = row_echelon_form(mat, None).expect("no right-hand side");

    let pivots: BTreeSet<Dim> = rr.iter().map(|(c, _)| *c).collect();
    dimensions
        .into_iter()
        .filter(|d| !pivots.contains(d))
        .map(|d| back_substitute(&rr, QQVector::of_term(d, QQ::one())))
        .collect()
}

/// Solve `mat * x = b` for `x`. Returns `None` if no solution exists.
pub fn solve(mat: &QQMatrix, b: &QQVector) -> Option<QQVector> {
    let b_column = Dim::unused(&mat.column_set());
    let mut augmented = mat.clone();
    augmented.add_column(b_column, b.clone());
    let rr = row_echelon_form(augmented, Some(b_column)).ok()?;
    let soln = back_substitute(&rr, QQVector::of_term(b_column, QQ::one()));
    let (_, rest) = soln.pivot(b_column);
    Some(-rest)
}

/// Given two matrices `A` and `B`, compute matrices `C` and `D` such that
/// `C*A = D*B` and the rows of `C*A` form a basis for the intersection of the
/// rowspaces of `A` and `B`.
pub fn intersect_rowspace(a: &QQMatrix, b: &QQMatrix) -> (QQMatrix, QQMatrix) {
    // Renumber the rows of each matrix `0..n` so that interlacing cannot
    // overflow; C's and D's columns are renumbered back at the end.
    let (a, a_rows) = compact_rows(a);
    let (b, b_rows) = compact_rows(b);
    // Column 2i holds row i of A; column 2i+1 holds row i of -B.
    let mut mat_a = QQMatrix::zero();
    for (i, j, k) in a.entries() {
        mat_a.add_entry(j, interlaced(i, false), k.clone());
    }
    let mut mat = mat_a.clone();
    for (i, j, k) in b.entries() {
        mat.add_entry(j, interlaced(i, true), -k);
    }

    let mut c = QQMatrix::zero();
    let mut d = QQMatrix::zero();
    let mut found = 0;

    // Walk the rows present at the start; the loop adds rows to `mat`.
    let snapshot: Vec<Dim> = mat.row_set().into_iter().collect();
    for col in snapshot {
        let extra_row = Dim::unused(&mat.row_set());
        let mut candidate = mat.clone();
        candidate.add_row(extra_row, mat_a.row(col));
        if let Some(solution) = solve(&candidate, &QQVector::of_term(extra_row, QQ::one())) {
            let (c_row, d_row) = solution.deinterlace();
            c.add_row(Dim::of_index(found), restore(&c_row, &a_rows));
            d.add_row(Dim::of_index(found), restore(&d_row, &b_rows));
            mat = candidate;
            found += 1;
        }
    }
    (c, d)
}

/// Compute the pushout of two matrices in the category of rational vector
/// spaces: a pair `(C, D)` such that `C*A = D*B` and that is universal among
/// all such pairs.
///
/// Concretely, the row pairs `(C_i, D_i)` form a basis of the pairs of row
/// vectors `(c, d)` with `c*A = d*B`, where `c` is zero outside the nonzero
/// rows of `A` and `d` is zero outside the nonzero rows of `B`. (A coefficient
/// on an all-zero row is unconstrained, and there are infinitely many such
/// rows, so they are excluded.)
pub fn pushout(a: &QQMatrix, b: &QQMatrix) -> (QQMatrix, QQMatrix) {
    // As in `intersect_rowspace`, interlace renumbered rows.
    let (a, a_rows) = compact_rows(a);
    let (b, b_rows) = compact_rows(b);
    let mut interleaved = QQMatrix::zero();
    for (i, j, k) in a.entries() {
        interleaved.add_entry(j, interlaced(i, false), k.clone());
    }
    for (i, j, k) in b.entries() {
        interleaved.add_entry(j, interlaced(i, true), -k);
    }
    let pairs = nullspace(&interleaved, interleaved.column_set());

    let mut c = QQMatrix::zero();
    let mut d = QQMatrix::zero();
    for (i, soln) in pairs.into_iter().enumerate() {
        let (sc, sd) = soln.deinterlace();
        c.add_row(Dim::of_index(i), restore(&sc, &a_rows));
        d.add_row(Dim::of_index(i), restore(&sd, &b_rows));
    }
    (c, d)
}

/// `m` with its rows renumbered `0..n` in order, and the original index of
/// each row.
fn compact_rows(m: &QQMatrix) -> (QQMatrix, Vec<Dim>) {
    let rows: Vec<Dim> = m.row_set().into_iter().collect();
    let compact = QQMatrix::of_rows(rows.iter().map(|&i| m.row(i)));
    (compact, rows)
}

/// Where row `i` of a [`compact_rows`] matrix goes when two are interlaced.
///
/// Assumes `0 <= i < 2^62`, which holds for row numbers of a matrix that
/// fits in memory.
fn interlaced(i: Dim, odd: bool) -> Dim {
    #[expect(
        clippy::expect_used,
        reason = "a matrix with 2^62 rows does not fit in memory"
    )]
    i.interlaced(odd).expect("interlaced: more than 2^62 rows")
}

/// `v`, indexed by renumbered rows, indexed by the original rows instead.
///
/// Assumes every dimension of `v` is a position in `rows`, which holds for
/// solutions over the columns of an interlaced pair of [`compact_rows`]
/// matrices.
fn restore(v: &QQVector, rows: &[Dim]) -> QQVector {
    v.iter()
        .map(|(d, k)| {
            #[expect(
                clippy::expect_used,
                reason = "a solution's dimensions are columns of the interlaced matrix"
            )]
            let row = usize::try_from(d.0)
                .ok()
                .and_then(|d| rows.get(d))
                .expect("restore: dimension is not a renumbered row");
            (*row, k.clone())
        })
        .collect()
}

/// Given `A` and `B`, find `C` such that `C*B = A` if one exists. `C` exists
/// when the rowspace of `B` contains every row of `A`.
pub fn divide_right(a: &QQMatrix, b: &QQMatrix) -> Option<QQMatrix> {
    let b_t = b.transpose();
    let mut div = QQMatrix::zero();
    for (i, row) in a.rows_iter() {
        div.add_row(i, solve(&b_t, row)?);
    }
    Some(div)
}

/// Given `A` and `B`, find `C` such that `B*C = A` if one exists. `C` exists
/// when the columnspace of `B` contains every column of `A`.
pub fn divide_left(a: &QQMatrix, b: &QQMatrix) -> Option<QQMatrix> {
    divide_right(&a.transpose(), &b.transpose()).map(|m| m.transpose())
}

/// The (left) Jordan chain generated by `v` with eigenvalue `lambda` of `a`:
/// the sequence `v_0, v_1, ..., v_n` where `v_0 = v`, `v_{i+1} = v_i*A -
/// lambda*v_i`, and `v_n*A - lambda*v_n = 0`.
///
/// Returns `None` if there is no such chain, which is exactly when `v` does
/// not lie in the generalised eigenspace of `lambda`.
pub fn jordan_chain(a: &QQMatrix, lambda: &QQ, v: QQVector) -> Option<Vec<QQVector>> {
    // Every vector in the chain is supported on these coordinates, and a
    // chain's vectors are linearly independent (except the chain [0]), so a
    // chain is no longer than this.
    let mut coords = a.row_set();
    coords.extend(a.column_set());
    coords.extend(v.iter().map(|(d, _)| d));
    let max_len = coords.len().max(1);

    let mut chain: Vec<QQVector> = Vec::new();
    let mut current = v;
    while chain.len() < max_len {
        let residual = a.vector_left_mul(&current) - &current.scalar_mul(lambda);
        chain.push(current);
        if residual.is_zero() {
            return Some(chain);
        }
        current = residual;
    }
    None
}

#[cfg(test)]
mod properties {
    use std::collections::BTreeSet;

    use proptest::prelude::*;

    use super::*;
    use crate::linalg::testing::{dim, independent, rank, rows, small_matrix, small_vector};
    use crate::num::testing::small_qq;

    /// A dimension at the extremes of `i64`, chosen by `d`.
    fn extreme(d: Dim) -> Dim {
        match d.0 {
            0 => Dim(i64::MIN),
            1 => Dim(i64::MIN + 1),
            2 => Dim(i64::MAX - 1),
            _ => Dim(i64::MAX),
        }
    }

    /// Small matrices whose rows are either small or at the extremes of
    /// `i64` (where interlacing row indices would overflow).
    fn rows_anywhere() -> impl Strategy<Value = QQMatrix> {
        prop_oneof![
            small_matrix(),
            small_matrix().prop_map(|a| a.entries().fold(QQMatrix::zero(), |mut m, (i, j, k)| {
                m.add_entry(extreme(i), j, k.clone());
                m
            })),
        ]
    }

    proptest! {
        /// `solve` is sound (`A x = b`) and complete for consistent systems.
        #[test]
        fn solve_spec(a in small_matrix(), x0 in small_vector(), b in small_vector()) {
            if let Some(x) = solve(&a, &b) {
                prop_assert_eq!(a.vector_right_mul(&x), b);
            }
            let b0 = a.vector_right_mul(&x0);
            let x = solve(&a, &b0);
            prop_assert!(x.is_some());
            if let Some(x) = x {
                prop_assert_eq!(a.vector_right_mul(&x), b0);
            }
        }

        /// `solve` and `nullspace` work wherever the columns are, including
        /// at the extremes of `i64` (where a naively chosen extra column
        /// would overflow).
        #[test]
        fn solve_and_nullspace_at_extreme_dims(a in small_matrix(), x0 in small_vector()) {
            let a = a
                .entries()
                .fold(QQMatrix::zero(), |mut m, (i, j, k)| {
                    m.add_entry(i, extreme(j), k.clone());
                    m
                });
            let x0: QQVector = x0.iter().map(|(d, c)| (extreme(d), c.clone())).collect();
            let b0 = a.vector_right_mul(&x0);
            let x = solve(&a, &b0);
            prop_assert!(x.as_ref().is_some_and(|x| a.vector_right_mul(x) == b0));

            let dims: Vec<Dim> = (0..4).map(|d| extreme(Dim(d))).collect();
            let ns = nullspace(&a, dims.iter().copied());
            prop_assert!(ns.iter().all(|v| a.vector_right_mul(v).is_zero()));
            prop_assert!(independent(&ns));
            prop_assert_eq!(ns.len(), 4 - rank(&rows(&a)));
        }

        /// `nullspace(A, dims)` is a basis of `{x : A x = 0, x zero outside
        /// dims}`. That space is the kernel of `A` with its columns outside
        /// `dims` deleted, so its dimension is `|dims| − rank` of that matrix.
        #[test]
        fn nullspace_spec(
            a in small_matrix(),
            dims in prop::collection::vec(dim(-1..6), 0..8),
        ) {
            let ns = nullspace(&a, dims.iter().copied());
            for v in &ns {
                prop_assert!(a.vector_right_mul(v).is_zero());
                prop_assert!(v.iter().all(|(d, _)| dims.contains(&d)));
            }
            prop_assert!(independent(&ns));
            let distinct: BTreeSet<Dim> = dims.iter().copied().collect();
            let restricted: Vec<QQVector> = a
                .rows_iter()
                .map(|(_, r)| r.iter().filter(|(d, _)| distinct.contains(d)).map(|(d, c)| (d, c.clone())).collect())
                .collect();
            prop_assert_eq!(ns.len(), distinct.len() - rank(&restricted));
        }

        #[test]
        fn divide_spec(a in small_matrix(), b in small_matrix(), c0 in small_matrix()) {
            if let Some(c) = divide_right(&a, &b) {
                prop_assert_eq!(&c * &b, a.clone());
            }
            if let Some(c) = divide_left(&a, &b) {
                prop_assert_eq!(&b * &c, a);
            }
            let a_right = &c0 * &b;
            prop_assert!(divide_right(&a_right, &b).is_some());
            let a_left = &b * &c0;
            prop_assert!(divide_left(&a_left, &b).is_some());
        }

        /// `C A = D B`, and its rows are a basis of rowspace(A) ∩ rowspace(B).
        #[test]
        fn intersect_rowspace_spec(a in rows_anywhere(), b in rows_anywhere()) {
            let (c, d) = intersect_rowspace(&a, &b);
            let ca = &c * &a;
            prop_assert_eq!(&ca, &(&d * &b));
            let basis = rows(&ca);
            prop_assert!(independent(&basis));
            let (ra, rb) = (rows(&a), rows(&b));
            let both: Vec<QQVector> = ra.iter().chain(&rb).cloned().collect();
            prop_assert_eq!(basis.len() + rank(&both), rank(&ra) + rank(&rb));
        }

        /// The rows `(c_i, d_i)` of the pushout form a basis of all pairs
        /// `(e, f)` (over the nonzero rows of A and B) with `e A = f B`.
        #[test]
        fn pushout_spec(a in rows_anywhere(), b in rows_anywhere()) {
            let (c, d) = pushout(&a, &b);
            prop_assert_eq!(&c * &a, &d * &b);
            // c is over the rows of A, and d over those of B.
            prop_assert!(c.column_set().is_subset(&a.row_set()));
            prop_assert!(d.column_set().is_subset(&b.row_set()));
            // Pair i as one vector: c_i's entry for the k-th row of A at k,
            // then d_i's entry for the k-th row of B after those.
            let (a_rows, b_rows) = (a.row_set(), b.row_set());
            let pair = |i: Dim| -> QQVector {
                let left = a_rows.iter().map(|&r| c.entry(i, r));
                let right = b_rows.iter().map(|&r| d.entry(i, r));
                (0..).map(Dim).zip(left.chain(right)).collect()
            };
            let pairs: Vec<QQVector> = (0..)
                .map(Dim)
                .take_while(|i| c.row_set().contains(i) || d.row_set().contains(i))
                .map(pair)
                .collect();
            prop_assert_eq!(pairs.len(), c.row_set().union(&d.row_set()).count());
            prop_assert!(independent(&pairs));
            let (ra, rb) = (rows(&a), rows(&b));
            let both: Vec<QQVector> = ra.iter().chain(&rb).cloned().collect();
            prop_assert_eq!(pairs.len(), a.nb_rows() + b.nb_rows() - rank(&both));
        }

        /// `jordan_chain` returns a chain satisfying the definition exactly
        /// when `v` is in the generalised eigenspace of `λ`, that is, when
        /// `v (A − λI)^k = 0` for `k` the number of coordinates involved.
        #[test]
        fn jordan_chain_exists_iff_generalised_eigenvector(
            a in small_matrix(),
            lambda in small_qq(),
            v in small_vector(),
        ) {
            let step = |x: &QQVector| a.vector_left_mul(x) - &x.scalar_mul(&lambda);
            let mut coords = a.row_set();
            coords.extend(a.column_set());
            coords.extend(v.iter().map(|(d, _)| d));
            let power = (0..coords.len()).fold(v.clone(), |x, _| step(&x));
            let chain = jordan_chain(&a, &lambda, v.clone());
            prop_assert_eq!(chain.is_some(), power.is_zero());
            if let Some(chain) = chain {
                prop_assert_eq!(chain.first(), Some(&v));
                for w in chain.windows(2) {
                    if let [x, y] = w {
                        prop_assert_eq!(&step(x), y);
                    }
                }
                prop_assert!(chain.last().is_some_and(|x| step(x).is_zero()));
            }
        }

        /// For `A = λI + N` with `N` strictly upper triangular (nilpotent),
        /// every vector has a finite Jordan chain satisfying the definition.
        #[test]
        fn jordan_chain_spec(
            lambda in small_qq(),
            entries in prop::collection::vec((0..4_i64, 0..4_i64, small_qq()), 0..8),
            v in small_vector(),
        ) {
            let n = entries
                .into_iter()
                .filter(|(i, j, _)| i < j)
                .fold(QQMatrix::zero(), |mut m, (i, j, k)| {
                    m.add_entry(Dim(i), Dim(j), k);
                    m
                });
            let a = n + &QQMatrix::identity((0..4).map(Dim)).scalar_mul(&lambda);
            let chain = jordan_chain(&a, &lambda, v.clone());
            prop_assert!(chain.is_some());
            let chain = chain.unwrap_or_default();
            let step = |x: &QQVector| a.vector_left_mul(x) - &x.scalar_mul(&lambda);
            prop_assert_eq!(chain.first(), Some(&v));
            for w in chain.windows(2) {
                if let [x, y] = w {
                    prop_assert_eq!(&step(x), y);
                }
            }
            prop_assert!(chain.last().is_some_and(|x| step(x).is_zero()));
        }
    }
}
