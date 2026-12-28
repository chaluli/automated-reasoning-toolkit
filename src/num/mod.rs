//! Arbitrary-precision integers ([`ZZ`]) and rationals ([`QQ`]).
//!
//! Two interchangeable backends provide the same API:
//! - `num-backend` (default): pure Rust, via `num-bigint`/`num-rational`;
//! - `gmp`: GMP via `rug`, which is faster but needs a C toolchain.
//!
//! Cargo features are additive, so both may be enabled at once (for example,
//! when `gmp` is added without disabling default features). In that case
//! `gmp` is used.

#[cfg(not(any(feature = "num-backend", feature = "gmp")))]
compile_error!("enable a number backend: the `num-backend` (default) or `gmp` feature");

/// Implement `+`, `-`, `*` (with their `…Assign` forms), unary `-` and
/// [`Sum`](std::iter::Sum) for a number type, for every combination of owned
/// and borrowed operands, in terms of the type's private `add_ref`,
/// `sub_ref`, `mul_ref` and `neg_ref`.
macro_rules! impl_arith_ops {
    ($T:ident) => {
        impl_binop!($T, Add, add, AddAssign, add_assign, add_ref);
        impl_binop!($T, Sub, sub, SubAssign, sub_assign, sub_ref);
        impl_binop!($T, Mul, mul, MulAssign, mul_assign, mul_ref);
        impl std::ops::Neg for $T {
            type Output = $T;
            fn neg(self) -> $T {
                self.neg_ref()
            }
        }
        impl std::ops::Neg for &$T {
            type Output = $T;
            fn neg(self) -> $T {
                self.neg_ref()
            }
        }
        impl std::iter::Sum for $T {
            fn sum<I: Iterator<Item = $T>>(iter: I) -> $T {
                iter.fold($T::zero(), |acc, x| acc + x)
            }
        }
    };
}

/// Implement exact division `/` (and `/=`) in terms of a private `div_ref`.
/// Division by zero panics; this is documented on each type that uses it.
macro_rules! impl_div_op {
    ($T:ident) => {
        impl_binop!($T, Div, div, DivAssign, div_assign, div_ref);
    };
}

macro_rules! impl_binop {
    ($T:ident, $Op:ident, $op:ident, $OpAssign:ident, $op_assign:ident, $f:ident) => {
        impl std::ops::$Op<&$T> for &$T {
            type Output = $T;
            fn $op(self, rhs: &$T) -> $T {
                self.$f(rhs)
            }
        }
        impl std::ops::$Op<$T> for &$T {
            type Output = $T;
            fn $op(self, rhs: $T) -> $T {
                self.$f(&rhs)
            }
        }
        impl std::ops::$Op<&$T> for $T {
            type Output = $T;
            fn $op(self, rhs: &$T) -> $T {
                self.$f(rhs)
            }
        }
        impl std::ops::$Op<$T> for $T {
            type Output = $T;
            fn $op(self, rhs: $T) -> $T {
                self.$f(&rhs)
            }
        }
        impl std::ops::$OpAssign<&$T> for $T {
            fn $op_assign(&mut self, rhs: &$T) {
                *self = self.$f(rhs);
            }
        }
        impl std::ops::$OpAssign<$T> for $T {
            fn $op_assign(&mut self, rhs: $T) {
                *self = self.$f(&rhs);
            }
        }
    };
}

/// Whether `s` is a decimal integer literal: an optional sign (`+` or `-`,
/// only if `signed`) followed by one or more ASCII digits, and nothing else
/// (no whitespace or digit separators). Both backends validate input with
/// this before parsing, so that they accept exactly the same strings.
fn is_decimal(s: &str, signed: bool) -> bool {
    let digits = match s.strip_prefix(['+', '-']) {
        Some(rest) if signed => rest,
        Some(_) => return false,
        None => s,
    };
    !digits.is_empty() && digits.bytes().all(|b| b.is_ascii_digit())
}

#[cfg(all(feature = "num-backend", not(feature = "gmp")))]
mod num_impl;

#[cfg(feature = "gmp")]
mod rug_impl;

#[cfg(all(feature = "num-backend", not(feature = "gmp")))]
pub use num_impl::{QQ, ZZ};

#[cfg(feature = "gmp")]
pub use rug_impl::{QQ, ZZ};

// With both backends enabled, `gmp` is used and `num-rational` is not (the
// other `num-backend` crates are used elsewhere).
#[cfg(all(feature = "num-backend", feature = "gmp"))]
use num_rational as _;

/// How integer division rounds the exact quotient `a / b` to an integer `q`.
///
/// Each mode also fixes the remainder `r = a - b*q`. For `b != 0`:
///
/// | Mode | `q` | `r` | Used by |
/// |---|---|---|---|
/// | [`Truncate`](Self::Truncate) | toward zero | `0` or the sign of `a` | C99, Java, Rust `/` and `%` |
/// | [`Floor`](Self::Floor) | toward negative infinity | `0` or the sign of `b` | Python `//` and `%`, Haskell `div`/`mod` |
/// | [`Euclid`](Self::Euclid) | so that `0 <= r < \|b\|` | `0 <= r < \|b\|` | SMT-LIB `div`/`mod`, Rust `div_euclid`/`rem_euclid` |
///
/// In every mode `|r| < |b|`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Rounding {
    /// Round toward zero: `trunc(a / b)`.
    Truncate,
    /// Round toward negative infinity: `floor(a / b)`.
    Floor,
    /// Round so that the remainder is nonnegative: `floor(a / b)` if
    /// `b > 0`, and `ceil(a / b)` if `b < 0`.
    Euclid,
}

impl ZZ {
    /// The quotient of `self / b`, rounded according to `rounding`.
    ///
    /// # Panics
    ///
    /// Panics if `b` is zero.
    pub fn idiv(&self, b: &Self, rounding: Rounding) -> ZZ {
        let q = self.div_floor(b);
        // Floor division is exact or rounds down; the other modes round up
        // instead in some inexact cases.
        let exact = (&q * b) == *self;
        let round_up = !exact
            && match rounding {
                // The exact quotient is negative.
                Rounding::Truncate => q.is_negative(),
                Rounding::Floor => false,
                Rounding::Euclid => b.is_negative(),
            };
        if round_up {
            q + &ZZ::one()
        } else {
            q
        }
    }

    /// The remainder `self - b * self.idiv(b, rounding)`.
    ///
    /// # Panics
    ///
    /// Panics if `b` is zero.
    pub fn modulo(&self, b: &Self, rounding: Rounding) -> Self {
        self - &(b * &self.idiv(b, rounding))
    }

    /// [`idiv`](Self::idiv), or `None` if `b` is zero.
    pub fn checked_idiv(&self, b: &Self, rounding: Rounding) -> Option<ZZ> {
        (!b.is_zero()).then(|| self.idiv(b, rounding))
    }

    /// [`modulo`](Self::modulo), or `None` if `b` is zero.
    pub fn checked_modulo(&self, b: &Self, rounding: Rounding) -> Option<Self> {
        (!b.is_zero()).then(|| self.modulo(b, rounding))
    }
}

impl QQ {
    /// The integer quotient of `self / b`, rounded according to `rounding`.
    ///
    /// # Panics
    ///
    /// Panics if `b` is zero.
    pub fn idiv(&self, b: &Self, rounding: Rounding) -> ZZ {
        let x = self / b;
        let round_up = match rounding {
            Rounding::Truncate => x.is_negative(),
            Rounding::Floor => false,
            Rounding::Euclid => b.is_negative(),
        };
        if round_up {
            x.ceiling()
        } else {
            x.floor()
        }
    }

    /// The remainder `self - b * self.idiv(b, rounding)`.
    ///
    /// # Panics
    ///
    /// Panics if `b` is zero.
    pub fn modulo(&self, b: &Self, rounding: Rounding) -> Self {
        self - b * Self::of_zz(&self.idiv(b, rounding))
    }

    /// [`idiv`](Self::idiv), or `None` if `b` is zero.
    pub fn checked_idiv(&self, b: &Self, rounding: Rounding) -> Option<ZZ> {
        (!b.is_zero()).then(|| self.idiv(b, rounding))
    }

    /// [`modulo`](Self::modulo), or `None` if `b` is zero.
    pub fn checked_modulo(&self, b: &Self, rounding: Rounding) -> Option<Self> {
        (!b.is_zero()).then(|| self.modulo(b, rounding))
    }

    /// The exact quotient `self / b`, or `None` if `b` is zero.
    pub fn checked_div(&self, b: &Self) -> Option<Self> {
        (!b.is_zero()).then(|| self / b)
    }

    /// The reciprocal `1 / self`, or `None` if `self` is zero.
    pub fn checked_inverse(&self) -> Option<Self> {
        (!self.is_zero()).then(|| self.inverse())
    }
}

#[cfg(test)]
pub(crate) mod testing;

/// Backend-independent specification of `ZZ` and `QQ`; runs against
/// whichever backend is enabled.
#[cfg(test)]
mod properties {
    use proptest::prelude::*;

    use super::testing::{nonzero_qq, nonzero_zz, qq, rounding, zz};
    use super::{Rounding, QQ, ZZ};

    proptest! {
        /// The checked operations fail exactly on division by zero, and
        /// otherwise agree with the unchecked ones.
        #[test]
        fn checked_division_fails_exactly_on_zero(
            a in qq(),
            b in prop_oneof![Just(QQ::zero()), qq()],
            m in zz(),
            n in prop_oneof![Just(ZZ::zero()), zz()],
            r in rounding(),
        ) {
            prop_assert_eq!(a.checked_div(&b), (!b.is_zero()).then(|| &a / &b));
            prop_assert_eq!(b.checked_inverse(), (!b.is_zero()).then(|| b.inverse()));
            prop_assert_eq!(a.checked_idiv(&b, r), (!b.is_zero()).then(|| a.idiv(&b, r)));
            prop_assert_eq!(a.checked_modulo(&b, r), (!b.is_zero()).then(|| a.modulo(&b, r)));
            prop_assert_eq!(m.checked_idiv(&n, r), (!n.is_zero()).then(|| m.idiv(&n, r)));
            prop_assert_eq!(m.checked_modulo(&n, r), (!n.is_zero()).then(|| m.modulo(&n, r)));
        }

        /// Integer division agrees with rational division rounded the same
        /// way, and `a = q*b + r`.
        #[test]
        fn zz_idiv_modulo(a in zz(), b in nonzero_zz(), rounding in rounding()) {
            let (q, r) = (a.idiv(&b, rounding), a.modulo(&b, rounding));
            prop_assert_eq!(&q, &QQ::of_zz(&a).idiv(&QQ::of_zz(&b), rounding));
            prop_assert_eq!(&q * &b + &r, a);
        }

        #[test]
        fn zz_gcd_lcm(a in zz(), b in zz()) {
            let g = a.gcd(&b);
            prop_assert!(!g.is_negative());
            if g.is_zero() {
                prop_assert!(a.is_zero() && b.is_zero());
            } else {
                prop_assert!(a.modulo(&g, Rounding::Floor).is_zero() && b.modulo(&g, Rounding::Floor).is_zero());
                // a/g and b/g are coprime, so g is the *greatest* common divisor.
                prop_assert_eq!(a.idiv(&g, Rounding::Floor).gcd(&b.idiv(&g, Rounding::Floor)), ZZ::one());
            }
            let l = a.lcm(&b);
            if !l.is_zero() {
                prop_assert!(l.modulo(&a, Rounding::Floor).is_zero() && l.modulo(&b, Rounding::Floor).is_zero());
                prop_assert_eq!(&g * &l, (&a * &b).abs());
            }
        }

        #[test]
        fn zz_order_agrees_with_arithmetic(a in zz(), b in zz()) {
            prop_assert_eq!(a < b, (&b - &a).is_positive());
        }

        #[test]
        fn zz_conversions_round_trip(n in any::<i64>()) {
            let z = ZZ::of_i64(n);
            prop_assert_eq!(z.to_i64(), Some(n));
            prop_assert_eq!(ZZ::of_string(&z.to_string()), Some(z));
        }

        #[test]
        fn qq_field_inverse(a in qq(), b in nonzero_qq()) {
            prop_assert_eq!(&b * &b.inverse(), QQ::one());
            prop_assert_eq!(&a / &b, &a * &b.inverse());
            prop_assert_eq!(&a / &b * &b, a);
        }

        #[test]
        fn qq_floor_and_ceiling(a in qq()) {
            let f = QQ::of_zz(&a.floor());
            let c = QQ::of_zz(&a.ceiling());
            prop_assert!(f <= a && a < &f + &QQ::one());
            prop_assert!(&c - &QQ::one() < a && a <= c);
            prop_assert_eq!(f == c, a.is_integer());
        }

        /// For every rounding mode, `a = b*q + r` with `q` an integer and
        /// `|r| < |b|`, and `q` (equivalently `r`) is chosen as documented on
        /// [`Rounding`].
        #[test]
        fn qq_idiv_modulo(a in qq(), b in nonzero_qq(), rounding in rounding()) {
            let q = QQ::of_zz(&a.idiv(&b, rounding));
            let r = a.modulo(&b, rounding);
            prop_assert_eq!(&(&b * &q + &r), &a);
            prop_assert!(r.abs() < b.abs());
            let x = &a / &b;
            match rounding {
                Rounding::Truncate => {
                    prop_assert!(q.abs() <= x.abs() && x.abs() < q.abs() + QQ::one());
                    prop_assert!(r.is_zero() || r.is_negative() == a.is_negative());
                }
                Rounding::Floor => {
                    prop_assert!(q <= x && x < &q + &QQ::one());
                    prop_assert!(r.is_zero() || r.is_negative() == b.is_negative());
                }
                Rounding::Euclid => prop_assert!(!r.is_negative()),
            }
        }

        /// `gcd(a, b)` is the largest `g` with `a/g` and `b/g` both integers.
        #[test]
        fn qq_gcd_lcm(a in qq(), b in qq()) {
            let g = a.gcd(&b);
            prop_assert!(!g.is_negative());
            if g.is_zero() {
                prop_assert!(a.is_zero() && b.is_zero());
            } else {
                let (x, y) = (&a / &g, &b / &g);
                prop_assert!(x.is_integer() && y.is_integer());
                prop_assert_eq!(x.numerator().gcd(&y.numerator()), ZZ::one());
            }
        }

        /// `lcm(a, b)` is the smallest positive `l` with `l/a` and `l/b`
        /// both integers, and `lcm(a, 0) = 0`.
        #[test]
        fn qq_lcm(a in qq(), b in qq()) {
            let l = a.lcm(&b);
            prop_assert!(!l.is_negative());
            if a.is_zero() || b.is_zero() {
                prop_assert!(l.is_zero());
            } else {
                let (x, y) = (&l / &a, &l / &b);
                prop_assert!(x.is_integer() && y.is_integer());
                // l/a and l/b are coprime, so no smaller multiple exists.
                prop_assert_eq!(x.numerator().gcd(&y.numerator()), ZZ::one());
            }
        }

        /// Rationals are kept in lowest terms with a positive denominator,
        /// however they are constructed.
        #[test]
        fn qq_lowest_terms(n in any::<i32>(), d in 1_i64..1000, k in 1_i64..1000) {
            let n = i64::from(n);
            let q = QQ::of_frac(n * k, d * k);
            prop_assert_eq!(&q, &QQ::of_frac(n, d));
            prop_assert_eq!(&QQ::of_string(&format!("{}/{}", n * k, d * k)), &q);
            if let Some(q) = q {
                prop_assert!(q.denominator().is_positive());
                prop_assert_eq!(q.numerator().gcd(&q.denominator()), ZZ::one());
            }
        }

        #[test]
        fn qq_parts_and_integrality(a in qq()) {
            prop_assert!(a.denominator().is_positive());
            prop_assert_eq!(a.numerator().gcd(&a.denominator()), ZZ::one());
            prop_assert_eq!(QQ::of_zz_frac(&a.numerator(), &a.denominator()), Some(a.clone()));
            prop_assert_eq!(a.to_zz().is_some(), a.is_integer());
            if let Some(z) = a.to_zz() {
                prop_assert_eq!(QQ::of_zz(&z), a);
            }
        }

        #[test]
        fn qq_order(a in qq(), b in qq()) {
            prop_assert_eq!(a < b, (&b - &a).is_positive());
        }

        #[test]
        fn qq_exp_is_repeated_multiplication(a in qq(), n in 0_u32..6) {
            let expected = (0..n).fold(QQ::one(), |acc, _| acc * &a);
            prop_assert_eq!(a.exp(n), expected);
        }

        #[test]
        fn qq_string_round_trip(a in qq()) {
            prop_assert_eq!(QQ::of_string(&a.to_string()), Some(a));
        }

        /// `of_string` is total: malformed input, including a zero
        /// denominator, yields `None` rather than a panic.
        #[test]
        fn qq_of_string_rejects_zero_denominator(n in any::<i64>()) {
            prop_assert_eq!(QQ::of_string(&format!("{n}/0")), None);
        }



        /// `of_frac` and `of_zz_frac` reject exactly a zero denominator.
        #[test]
        fn qq_of_frac_rejects_zero_denominator(n in any::<i64>(), d in any::<i64>()) {
            prop_assert_eq!(QQ::of_frac(n, d).is_none(), d == 0);
            prop_assert_eq!(
                QQ::of_zz_frac(&ZZ::of_i64(n), &ZZ::of_i64(d)).is_none(),
                d == 0
            );
        }

        /// Parsing accepts exactly the documented grammar, in every
        /// backend: `[+-]?digits` for `ZZ`, optionally followed by
        /// `/digits` (nonzero) for `QQ`.
        #[test]
        fn of_string_grammar(s in "[+\\- 0-9/_a]{0,6}") {
            let int = |t: &str| {
                let d = t.strip_prefix(['+', '-']).unwrap_or(t);
                !d.is_empty() && d.bytes().all(|b| b.is_ascii_digit())
            };
            let nat = |t: &str| !t.is_empty() && t.bytes().all(|b| b.is_ascii_digit());
            prop_assert_eq!(ZZ::of_string(&s).is_some(), int(&s));
            let qq_ok = match s.split_once('/') {
                Some((n, d)) => int(n) && nat(d) && d.bytes().any(|b| b != b'0'),
                None => int(&s),
            };
            prop_assert_eq!(QQ::of_string(&s).is_some(), qq_ok);
        }
    }
}
