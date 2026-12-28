//! Signatures for algebraic structures.

use crate::num::{QQ, ZZ};

/// A set with an associative binary operation `mul`.
///
/// Implementations must satisfy associativity; nothing checks it.
pub trait Semigroup: Clone {
    /// The product `a * b`.
    fn mul(a: &Self, b: &Self) -> Self;
}

/// A commutative group: associative, commutative `add` with identity `zero`
/// and inverse `negate`.
///
/// Implementations must satisfy these laws; nothing checks them. `is_zero`
/// must agree with `== zero()` (override it only for efficiency).
pub trait AbelianGroup: Clone + PartialEq {
    /// The identity of `add`.
    fn zero() -> Self;
    /// The sum `a + b`.
    fn add(a: &Self, b: &Self) -> Self;
    /// The inverse `-a`.
    fn negate(a: &Self) -> Self;

    /// The difference `a - b`: `add(a, negate(b))`.
    fn sub(a: &Self, b: &Self) -> Self {
        Self::add(a, &Self::negate(b))
    }
    /// Is `a` equal to `zero()`?
    fn is_zero(a: &Self) -> bool {
        *a == Self::zero()
    }
}

/// A commutative unital ring: `add` and `mul` are associative and
/// commutative with identities `zero` and `one`, `negate` gives additive
/// inverses, and `mul` distributes over `add`. Self-contained: every Ring is
/// automatically an [`AbelianGroup`] (under `add`) and a [`Semigroup`]
/// (under `mul`) via the blanket impls below.
///
/// Implementations must satisfy these laws; nothing checks them (linear
/// algebra, for example, relies on commutativity). `is_zero` must agree with
/// `== zero()` (override it only for efficiency).
pub trait Ring: Clone + PartialEq {
    /// The identity of `add`.
    fn zero() -> Self;
    /// The identity of `mul`.
    fn one() -> Self;
    /// The sum `a + b`.
    fn add(a: &Self, b: &Self) -> Self;
    /// The product `a * b`.
    fn mul(a: &Self, b: &Self) -> Self;
    /// The additive inverse `-a`.
    fn negate(a: &Self) -> Self;

    /// The difference `a - b`: `add(a, negate(b))`.
    fn sub(a: &Self, b: &Self) -> Self {
        Self::add(a, &Self::negate(b))
    }
    /// Is `a` equal to `zero()`?
    fn is_zero(a: &Self) -> bool {
        *a == Self::zero()
    }
}

impl<R: Ring> Semigroup for R {
    fn mul(a: &Self, b: &Self) -> Self {
        <R as Ring>::mul(a, b)
    }
}

impl<R: Ring> AbelianGroup for R {
    fn zero() -> Self {
        <R as Ring>::zero()
    }
    fn add(a: &Self, b: &Self) -> Self {
        <R as Ring>::add(a, b)
    }
    fn negate(a: &Self) -> Self {
        <R as Ring>::negate(a)
    }
    fn sub(a: &Self, b: &Self) -> Self {
        <R as Ring>::sub(a, b)
    }
    fn is_zero(a: &Self) -> bool {
        <R as Ring>::is_zero(a)
    }
}

/// A semilattice: an associative, commutative, idempotent `join`.
///
/// Implementations must satisfy these laws; nothing checks them.
pub trait Semilattice: Clone + PartialEq {
    /// The join (least upper bound) of `a` and `b`.
    fn join(a: &Self, b: &Self) -> Self;
}

/// A lattice: a semilattice with a dual `meet` operation, which is also
/// associative, commutative and idempotent, and satisfies the absorption
/// laws `join(a, meet(a, b)) = a` and `meet(a, join(a, b)) = a`.
///
/// Implementations must satisfy these laws; nothing checks them.
pub trait Lattice: Semilattice {
    /// The meet (greatest lower bound) of `a` and `b`.
    fn meet(a: &Self, b: &Self) -> Self;
}

// ---------------------------------------------------------------------------
// Ring impls for the project's bignum types
// ---------------------------------------------------------------------------

impl Ring for ZZ {
    fn zero() -> Self {
        Self::zero()
    }
    fn one() -> Self {
        Self::one()
    }
    fn add(a: &Self, b: &Self) -> Self {
        a + b
    }
    fn mul(a: &Self, b: &Self) -> Self {
        a * b
    }
    fn negate(a: &Self) -> Self {
        -a
    }
    fn sub(a: &Self, b: &Self) -> Self {
        a - b
    }
    fn is_zero(a: &Self) -> bool {
        a.is_zero()
    }
}

impl Ring for QQ {
    fn zero() -> Self {
        Self::zero()
    }
    fn one() -> Self {
        Self::one()
    }
    fn add(a: &Self, b: &Self) -> Self {
        a + b
    }
    fn mul(a: &Self, b: &Self) -> Self {
        a * b
    }
    fn negate(a: &Self) -> Self {
        -a
    }
    fn sub(a: &Self, b: &Self) -> Self {
        a - b
    }
    fn is_zero(a: &Self) -> bool {
        a.is_zero()
    }
}

#[cfg(test)]
pub(crate) mod laws {
    //! Reusable algebraic-law checks, usable from any module's proptests.

    use proptest::prelude::*;

    use super::{AbelianGroup, Ring};
    use crate::num::testing::{qq, zz};
    use crate::num::{QQ, ZZ};

    /// Abelian group laws for `add`, `zero`, `negate`, `sub`.
    pub(crate) fn abelian_group<G: AbelianGroup + std::fmt::Debug>(
        a: &G,
        b: &G,
        c: &G,
    ) -> Result<(), TestCaseError> {
        prop_assert_eq!(G::add(&G::add(a, b), c), G::add(a, &G::add(b, c)));
        prop_assert_eq!(G::add(a, b), G::add(b, a));
        prop_assert_eq!(G::add(a, &G::zero()), a.clone());
        prop_assert!(G::is_zero(&G::add(a, &G::negate(a))));
        prop_assert_eq!(G::sub(a, b), G::add(a, &G::negate(b)));
        prop_assert_eq!(G::is_zero(a), *a == G::zero());
        Ok(())
    }

    /// Commutative unital ring laws.
    pub(crate) fn commutative_ring<R: Ring + std::fmt::Debug>(
        a: &R,
        b: &R,
        c: &R,
    ) -> Result<(), TestCaseError> {
        abelian_group(a, b, c)?;
        prop_assert_eq!(R::mul(&R::mul(a, b), c), R::mul(a, &R::mul(b, c)));
        prop_assert_eq!(R::mul(a, b), R::mul(b, a));
        prop_assert_eq!(R::mul(a, &R::one()), a.clone());
        prop_assert_eq!(
            R::mul(a, &R::add(b, c)),
            R::add(&R::mul(a, b), &R::mul(a, c))
        );
        Ok(())
    }

    proptest! {
        #[test]
        fn zz_is_a_commutative_ring(a in zz(), b in zz(), c in zz()) {
            commutative_ring::<ZZ>(&a, &b, &c)?;
        }

        #[test]
        fn qq_is_a_commutative_ring(a in qq(), b in qq(), c in qq()) {
            commutative_ring::<QQ>(&a, &b, &c)?;
        }
    }
}
