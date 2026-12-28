//! Sparse vectors over a ring.
//!
//! Only nonzero entries are stored. Every public operation preserves the
//! invariant "no stored entry equals zero", so equality and `is_zero` are
//! correct without explicit normalisation.

use std::collections::btree_map::Entry;
use std::collections::{BTreeMap, BTreeSet};
use std::fmt;
use std::ops::{Add, AddAssign, Neg, Sub, SubAssign};

use super::Dim;
use crate::algebra::{AbelianGroup, Ring};

/// A sparse vector with coefficients drawn from a ring, indexed by [`Dim`].
///
/// Vectors form an abelian group under `+`, `-` and unary `-`, which are
/// implemented for owned and borrowed operands. The owned forms and `+=` /
/// `-=` reuse the left operand's storage.
#[derive(Clone, PartialEq, Eq, Hash)]
pub struct Vector<R> {
    entries: BTreeMap<Dim, R>,
}

impl<R: fmt::Debug> fmt::Debug for Vector<R> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_map().entries(self.entries.iter()).finish()
    }
}

impl<R: Ring> Default for Vector<R> {
    fn default() -> Self {
        Self::zero()
    }
}

impl<R: Ring> Vector<R> {
    /// The zero vector.
    pub fn zero() -> Self {
        Self {
            entries: BTreeMap::new(),
        }
    }

    /// A vector whose only nonzero entry is `coeff` at position `dim`.
    pub fn of_term(dim: Dim, coeff: R) -> Self {
        let mut v = Self::zero();
        v.add_term(dim, coeff);
        v
    }

    /// Number of nonzero entries.
    pub fn len(&self) -> usize {
        self.entries.len()
    }

    /// True iff every entry is zero.
    pub fn is_zero(&self) -> bool {
        self.entries.is_empty()
    }

    /// Alias for [`is_zero`](Self::is_zero); a sparse vector with no stored
    /// entries is exactly the zero vector.
    pub fn is_empty(&self) -> bool {
        self.is_zero()
    }

    /// Coefficient at `dim` (zero if no entry is stored there).
    pub fn coeff(&self, dim: Dim) -> R {
        self.entries.get(&dim).cloned().unwrap_or_else(R::zero)
    }

    /// Iterate `(dim, &coeff)` for each nonzero entry in ascending `dim` order.
    pub fn iter(&self) -> impl Iterator<Item = (Dim, &R)> + '_ {
        self.entries.iter().map(|(d, v)| (*d, v))
    }

    /// The smallest-dim nonzero entry, or `None` if the vector is zero.
    pub fn min_support(&self) -> Option<(Dim, &R)> {
        self.entries.iter().next().map(|(d, v)| (*d, v))
    }

    /// `k * self`.
    pub fn scalar_mul(&self, k: &R) -> Self {
        if R::is_zero(k) {
            return Self::zero();
        }
        let entries = self
            .entries
            .iter()
            .filter_map(|(d, v)| {
                let prod = R::mul(k, v);
                (!R::is_zero(&prod)).then_some((*d, prod))
            })
            .collect();
        Self { entries }
    }

    /// `self += k * other`, in place.
    pub fn add_scaled(&mut self, k: &R, other: &Self) {
        if R::is_zero(k) {
            return;
        }
        for (d, v) in &other.entries {
            self.add_term(*d, R::mul(k, v));
        }
    }

    /// Inner product `sum_i self_i * other_i`.
    pub fn dot(&self, other: &Self) -> R {
        let (small, large) = if self.len() <= other.len() {
            (self, other)
        } else {
            (other, self)
        };
        let mut acc = R::zero();
        for (d, v) in &small.entries {
            if let Some(w) = large.entries.get(d) {
                acc = R::add(&acc, &R::mul(v, w));
            }
        }
        acc
    }

    /// Replace the entry at `dim` with `coeff` (or remove it if zero).
    pub fn set(&mut self, dim: Dim, coeff: R) {
        if R::is_zero(&coeff) {
            self.entries.remove(&dim);
        } else {
            self.entries.insert(dim, coeff);
        }
    }

    /// Remove the entry at `dim`. Returns the coefficient that was there
    /// (`R::zero()` if none) and the vector with that position cleared.
    pub fn pivot(mut self, dim: Dim) -> (R, Self) {
        let v = self.entries.remove(&dim).unwrap_or_else(R::zero);
        (v, self)
    }

    /// Remove the smallest-dim entry, returning it and the rest of the
    /// vector.
    ///
    /// # Errors
    ///
    /// Returns `Err(self)` if `self` is zero.
    pub fn pop_min(mut self) -> Result<((Dim, R), Self), Self> {
        match self.entries.pop_first() {
            Some(pair) => Ok((pair, self)),
            None => Err(self),
        }
    }

    /// Apply `f` to each `(dim, coeff)`; entries that become zero are dropped.
    pub fn map<F>(self, mut f: F) -> Self
    where
        F: FnMut(Dim, R) -> R,
    {
        let entries = self
            .entries
            .into_iter()
            .filter_map(|(d, v)| {
                let new = f(d, v);
                (!R::is_zero(&new)).then_some((d, new))
            })
            .collect();
        Self { entries }
    }

    /// Pointwise binary operation, treating missing entries as zero on either
    /// side. Entries that become zero are dropped.
    pub fn merge<F>(self, other: Self, mut f: F) -> Self
    where
        F: FnMut(Dim, R, R) -> R,
    {
        let mut a = self.entries;
        let mut b = other.entries;
        let keys: BTreeSet<Dim> = a.keys().chain(b.keys()).copied().collect();
        let mut entries = BTreeMap::new();
        for k in keys {
            let va = a.remove(&k).unwrap_or_else(R::zero);
            let vb = b.remove(&k).unwrap_or_else(R::zero);
            let v = f(k, va, vb);
            if !R::is_zero(&v) {
                entries.insert(k, v);
            }
        }
        Self { entries }
    }

    /// Combine `self` and `other` into a single vector with `self`'s entry at
    /// `d` moved to `2d` and `other`'s entry at `d` moved to `2d + 1`.
    ///
    /// Returns `None` if a dimension `d` of either vector is outside
    /// `-2^62 <= d < 2^62`, so that `2d + 1` would not fit in a [`Dim`].
    pub fn interlace(&self, other: &Self) -> Option<Self> {
        let even = self
            .iter()
            .map(|(d, v)| Some((d.interlaced(false)?, v.clone())));
        let odd = other
            .iter()
            .map(|(d, v)| Some((d.interlaced(true)?, v.clone())));
        Some(Self {
            entries: even.chain(odd).collect::<Option<_>>()?,
        })
    }

    /// Inverse of [`interlace`](Self::interlace).
    pub fn deinterlace(&self) -> (Self, Self) {
        let mut even = BTreeMap::new();
        let mut odd = BTreeMap::new();
        for (d, v) in &self.entries {
            // Euclidean division, so that negative dimensions round-trip:
            // interlace maps -1 to -1 (odd), which must map back to -1.
            let half = Dim(d.0.div_euclid(2));
            if d.0.rem_euclid(2) == 0 {
                even.insert(half, v.clone());
            } else {
                odd.insert(half, v.clone());
            }
        }
        (Self { entries: even }, Self { entries: odd })
    }

    /// Add `k` to the entry at `dim`.
    pub fn add_term(&mut self, dim: Dim, k: R) {
        if R::is_zero(&k) {
            return;
        }
        match self.entries.entry(dim) {
            Entry::Occupied(mut o) => {
                let new = R::add(o.get(), &k);
                if R::is_zero(&new) {
                    o.remove();
                } else {
                    *o.get_mut() = new;
                }
            }
            Entry::Vacant(slot) => {
                slot.insert(k);
            }
        }
    }
}

// ---------------------------------------------------------------------------
// Operators
// ---------------------------------------------------------------------------

impl<R: Ring> AddAssign<&Vector<R>> for Vector<R> {
    fn add_assign(&mut self, rhs: &Vector<R>) {
        for (d, v) in &rhs.entries {
            self.add_term(*d, v.clone());
        }
    }
}

impl<R: Ring> SubAssign<&Vector<R>> for Vector<R> {
    fn sub_assign(&mut self, rhs: &Vector<R>) {
        for (d, v) in &rhs.entries {
            self.add_term(*d, R::negate(v));
        }
    }
}

impl<R: Ring> Add<&Vector<R>> for Vector<R> {
    type Output = Vector<R>;
    fn add(mut self, rhs: &Vector<R>) -> Vector<R> {
        self += rhs;
        self
    }
}

impl<R: Ring> Add for &Vector<R> {
    type Output = Vector<R>;
    fn add(self, rhs: &Vector<R>) -> Vector<R> {
        self.clone() + rhs
    }
}

impl<R: Ring> Sub<&Vector<R>> for Vector<R> {
    type Output = Vector<R>;
    fn sub(mut self, rhs: &Vector<R>) -> Vector<R> {
        self -= rhs;
        self
    }
}

impl<R: Ring> Sub for &Vector<R> {
    type Output = Vector<R>;
    fn sub(self, rhs: &Vector<R>) -> Vector<R> {
        self.clone() - rhs
    }
}

impl<R: Ring> Add for Vector<R> {
    type Output = Vector<R>;
    fn add(self, rhs: Vector<R>) -> Vector<R> {
        self + &rhs
    }
}

impl<R: Ring> Add<Vector<R>> for &Vector<R> {
    type Output = Vector<R>;
    fn add(self, rhs: Vector<R>) -> Vector<R> {
        rhs + self
    }
}

impl<R: Ring> Sub for Vector<R> {
    type Output = Vector<R>;
    fn sub(self, rhs: Vector<R>) -> Vector<R> {
        self - &rhs
    }
}

impl<R: Ring> Sub<Vector<R>> for &Vector<R> {
    type Output = Vector<R>;
    fn sub(self, rhs: Vector<R>) -> Vector<R> {
        -rhs + self
    }
}

impl<R: Ring> Neg for Vector<R> {
    type Output = Vector<R>;
    fn neg(mut self) -> Vector<R> {
        for v in self.entries.values_mut() {
            *v = R::negate(v);
        }
        self
    }
}

impl<R: Ring> Neg for &Vector<R> {
    type Output = Vector<R>;
    fn neg(self) -> Vector<R> {
        -self.clone()
    }
}

impl<R: Ring + fmt::Display> fmt::Display for Vector<R> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "[")?;
        let mut first = true;
        for (dim, v) in self.iter() {
            if !first {
                write!(f, ", ")?;
            }
            first = false;
            write!(f, "{dim}:{v}")?;
        }
        write!(f, "]")
    }
}

/// Collects `(dim, coeff)` pairs, summing coefficients at repeated dims.
impl<R: Ring> FromIterator<(Dim, R)> for Vector<R> {
    fn from_iter<I: IntoIterator<Item = (Dim, R)>>(iter: I) -> Self {
        let mut v = Self::zero();
        for (d, c) in iter {
            v.add_term(d, c);
        }
        v
    }
}

impl<R: Ring> IntoIterator for Vector<R> {
    type Item = (Dim, R);
    type IntoIter = std::collections::btree_map::IntoIter<Dim, R>;
    fn into_iter(self) -> Self::IntoIter {
        self.entries.into_iter()
    }
}

impl<R: Ring> AbelianGroup for Vector<R> {
    fn zero() -> Self {
        Self::zero()
    }
    fn add(a: &Self, b: &Self) -> Self {
        a + b
    }
    fn negate(a: &Self) -> Self {
        -a
    }
    fn is_zero(a: &Self) -> bool {
        a.is_zero()
    }
}

#[cfg(test)]
mod properties {
    //! Vectors are specified as finitely supported functions `Dim -> R`;
    //! every operation is checked pointwise against that model.

    use proptest::prelude::*;

    use super::*;
    use crate::algebra::laws;
    use crate::linalg::testing::{dim, vector};
    use crate::linalg::QQVector;
    use crate::num::testing::qq;
    use crate::num::QQ;

    /// A window of dimensions containing the support of every generated
    /// vector, including after interlacing (`2d` and `2d + 1`).
    fn window() -> impl Iterator<Item = Dim> {
        (-8..14).map(Dim)
    }

    proptest! {
        #[test]
        fn vector_is_an_abelian_group(u in vector(), v in vector(), w in vector()) {
            laws::abelian_group(&u, &v, &w)?;
        }

        /// Only nonzero entries are stored, so equality, `is_zero`, `len` and
        /// iteration agree with the function model.
        #[test]
        fn vector_stores_exactly_the_nonzero_entries(u in vector(), v in vector()) {
            let support: Vec<Dim> = window().filter(|d| !u.coeff(*d).is_zero()).collect();
            prop_assert_eq!(&u.iter().map(|(d, _)| d).collect::<Vec<_>>(), &support);
            prop_assert!(u.iter().all(|(d, c)| !c.is_zero() && *c == u.coeff(d)));
            prop_assert_eq!(u.len(), support.len());
            prop_assert_eq!(u.is_zero(), support.is_empty());
            prop_assert_eq!(u.min_support().map(|(d, _)| d), support.first().copied());
            prop_assert_eq!(u == v, window().all(|d| u.coeff(d) == v.coeff(d)));
            let collected: Vec<(Dim, QQ)> = u.clone().into_iter().collect();
            prop_assert_eq!(collected, u.iter().map(|(d, c)| (d, c.clone())).collect::<Vec<_>>());
        }

        /// Every operator form (owned, borrowed, compound assignment) computes
        /// the pointwise result.
        #[test]
        fn vector_pointwise_operations(u in vector(), v in vector(), k in qq(), d in dim(-4..7)) {
            let (sum_uv, diff, neg, scaled) = (&u + &v, &u - &v, -&u, u.scalar_mul(&k));
            prop_assert_eq!(&(u.clone() + &v), &sum_uv);
            prop_assert_eq!(&(u.clone() - &v), &diff);
            prop_assert_eq!(&(u.clone() + v.clone()), &sum_uv);
            prop_assert_eq!(&(&u + v.clone()), &sum_uv);
            prop_assert_eq!(&(u.clone() - v.clone()), &diff);
            prop_assert_eq!(&(&u - v.clone()), &diff);
            prop_assert_eq!(&-u.clone(), &neg);
            let mut acc = u.clone();
            acc += &v;
            prop_assert_eq!(&acc, &sum_uv);
            acc -= &v;
            prop_assert_eq!(&acc, &u);
            acc.add_scaled(&k, &v);
            for e in window() {
                prop_assert_eq!(sum_uv.coeff(e), u.coeff(e) + v.coeff(e));
                prop_assert_eq!(diff.coeff(e), u.coeff(e) - v.coeff(e));
                prop_assert_eq!(neg.coeff(e), -u.coeff(e));
                prop_assert_eq!(scaled.coeff(e), &k * u.coeff(e));
                prop_assert_eq!(acc.coeff(e), u.coeff(e) + &k * v.coeff(e));
                let term = if e == d { k.clone() } else { QQ::zero() };
                prop_assert_eq!(QQVector::of_term(d, k.clone()).coeff(e), term.clone());
                let mut added = u.clone();
                added.add_term(d, k.clone());
                prop_assert_eq!(added.coeff(e), u.coeff(e) + &term);
                let set = if e == d { k.clone() } else { u.coeff(e) };
                let mut with_set = u.clone();
                with_set.set(d, k.clone());
                prop_assert_eq!(with_set.coeff(e), set);
            }
            prop_assert_eq!(u.dot(&v), window().map(|e| u.coeff(e) * v.coeff(e)).sum::<QQ>());
        }

        #[test]
        fn vector_map_and_merge_are_pointwise(u in vector(), v in vector(), k in qq()) {
            let mapped = u.clone().map(|d, c| c * &k + QQ::of_i64(d.0));
            let merged = u.clone().merge(v.clone(), |_, a, b| &a * &b + &a);
            for e in window() {
                // `map` only visits stored (nonzero) entries.
                let expected = if u.coeff(e).is_zero() {
                    QQ::zero()
                } else {
                    u.coeff(e) * &k + QQ::of_i64(e.0)
                };
                prop_assert_eq!(mapped.coeff(e), expected);
                prop_assert_eq!(merged.coeff(e), u.coeff(e) * v.coeff(e) + u.coeff(e));
            }
        }

        #[test]
        fn vector_pivot_and_pop_min(u in vector(), d in dim(-4..7)) {
            let (c, rest) = u.clone().pivot(d);
            prop_assert_eq!(c, u.coeff(d));
            let mut cleared = u.clone();
            cleared.set(d, QQ::zero());
            prop_assert_eq!(rest, cleared);
            match u.clone().pop_min() {
                Ok(((m, c), rest)) => {
                    prop_assert_eq!(Some((m, &c)), u.min_support());
                    let mut cleared = u;
                    cleared.set(m, QQ::zero());
                    prop_assert_eq!(rest, cleared);
                }
                Err(same) => {
                    prop_assert!(u.is_zero());
                    prop_assert_eq!(same, u);
                }
            }
        }

        /// Summing duplicate dimensions when collecting.
        #[test]
        fn vector_from_iter_sums_duplicates(es in prop::collection::vec((dim(-3..6), qq()), 0..8)) {
            let v: QQVector = es.iter().cloned().collect();
            for e in window() {
                prop_assert_eq!(v.coeff(e), es.iter().filter(|(d, _)| *d == e).map(|(_, c)| c.clone()).sum::<QQ>());
            }
        }

        #[test]
        fn vector_interlace_round_trips(u in vector(), v in vector()) {
            let w = u.interlace(&v);
            prop_assert!(w.is_some());
            let w = w.unwrap_or_default();
            for d in -3..6 {
                prop_assert_eq!(w.coeff(Dim(2 * d)), u.coeff(Dim(d)));
                prop_assert_eq!(w.coeff(Dim(2 * d + 1)), v.coeff(Dim(d)));
            }
            prop_assert_eq!(w.deinterlace(), (u, v));
        }

        /// Interlacing fails exactly when a dimension `d` has no `2d + 1`.
        #[test]
        fn vector_interlace_fails_outside_range(d in any::<i64>(), odd in any::<bool>()) {
            let u = QQVector::of_term(Dim(d), QQ::one());
            let (a, b) = if odd { (QQVector::zero(), u) } else { (u, QQVector::zero()) };
            prop_assert_eq!(a.interlace(&b).is_some(), (-(1_i64 << 62)..1 << 62).contains(&d));
        }
    }
}
