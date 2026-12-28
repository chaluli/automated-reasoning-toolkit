//! Arithmetic backend on GMP, via the `rug` crate (the `gmp` feature).

use rug::ops::Pow;
use rug::{Integer, Rational};
use std::cmp::Ordering;
use std::fmt;

/// Unbounded integers.
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct ZZ(Integer);

impl_arith_ops!(ZZ);

impl ZZ {
    /// The integer `0`.
    pub fn zero() -> Self {
        Self(Integer::new())
    }

    /// The integer `1`.
    pub fn one() -> Self {
        Self(Integer::from(1))
    }

    /// The integer `n`.
    pub fn of_i64(n: i64) -> Self {
        Self(Integer::from(n))
    }

    /// Parse a decimal integer: an optional sign (`+` or `-`) followed by
    /// one or more ASCII digits, with no whitespace. Returns `None` for any
    /// other input.
    pub fn of_string(s: &str) -> Option<Self> {
        if !super::is_decimal(s, true) {
            return None;
        }
        Integer::from_str_radix(s, 10).ok().map(Self)
    }

    /// This integer as an `i64`, or `None` if it is out of range.
    pub fn to_i64(&self) -> Option<i64> {
        self.0.to_i64()
    }

    fn add_ref(&self, other: &Self) -> Self {
        Self(Integer::from(&self.0 + &other.0))
    }

    fn sub_ref(&self, other: &Self) -> Self {
        Self(Integer::from(&self.0 - &other.0))
    }

    fn mul_ref(&self, other: &Self) -> Self {
        Self(Integer::from(&self.0 * &other.0))
    }

    fn neg_ref(&self) -> Self {
        Self(Integer::from(-&self.0))
    }

    /// The absolute value `|self|`.
    pub fn abs(&self) -> Self {
        Self(self.0.clone().abs())
    }

    /// The quotient rounded toward negative infinity; the primitive behind
    /// [`ZZ::idiv`].
    ///
    /// # Panics
    ///
    /// Panics if `other` is zero.
    pub(crate) fn div_floor(&self, other: &Self) -> Self {
        Self(Integer::from(rug::ops::DivRounding::div_floor(
            &self.0, &other.0,
        )))
    }

    /// Greatest common divisor. Always nonnegative; `gcd(0, 0) = 0`.
    pub fn gcd(&self, other: &Self) -> Self {
        Self(self.0.clone().gcd(&other.0))
    }

    /// Least common multiple. Always nonnegative; `lcm(a, 0) = 0`.
    pub fn lcm(&self, other: &Self) -> Self {
        Self(self.0.clone().lcm(&other.0))
    }

    /// Is this integer `0`?
    pub fn is_zero(&self) -> bool {
        self.0.cmp0() == Ordering::Equal
    }

    /// Is this integer greater than `0`?
    pub fn is_positive(&self) -> bool {
        self.0.cmp0() == Ordering::Greater
    }

    /// Is this integer less than `0`?
    pub fn is_negative(&self) -> bool {
        self.0.cmp0() == Ordering::Less
    }
}

impl fmt::Display for ZZ {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}", self.0)
    }
}

impl From<i64> for ZZ {
    fn from(n: i64) -> Self {
        Self::of_i64(n)
    }
}

/// Unbounded rationals, always in lowest terms.
///
/// Division (`/` and `/=`) panics if the divisor is zero, like the primitive
/// integer types; check with [`QQ::is_zero`] first if necessary.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct QQ(Rational);

impl_arith_ops!(QQ);
impl_div_op!(QQ);

impl QQ {
    /// The rational `0`.
    pub fn zero() -> Self {
        Self(Rational::new())
    }

    /// The rational `1`.
    pub fn one() -> Self {
        Self(Rational::from(1))
    }

    /// The rational `n`.
    pub fn of_i64(n: i64) -> Self {
        Self(Rational::from(n))
    }

    /// The integer `z` as a rational.
    pub fn of_zz(z: &ZZ) -> Self {
        Self(Rational::from(z.0.clone()))
    }

    /// The fraction `num / den`, or `None` if `den` is zero.
    pub fn of_frac(num: i64, den: i64) -> Option<Self> {
        (den != 0).then(|| Self(Rational::from((num, den))))
    }

    /// The fraction `num / den`, or `None` if `den` is zero.
    pub fn of_zz_frac(num: &ZZ, den: &ZZ) -> Option<Self> {
        (!den.is_zero()).then(|| Self(Rational::from((num.0.clone(), den.0.clone()))))
    }

    /// Parse `n` or `n/d`, where `n` is a decimal integer with an optional
    /// sign and `d` is a nonzero decimal integer without a sign, with no
    /// whitespace (the format `Display` produces). Returns `None` for any
    /// other input.
    pub fn of_string(s: &str) -> Option<Self> {
        let (n, d) = s.split_once('/').unwrap_or((s, "1"));
        if !super::is_decimal(n, true) || !super::is_decimal(d, false) {
            return None;
        }
        let den = Integer::from_str_radix(d, 10).ok()?;
        if den.cmp0() == Ordering::Equal {
            return None;
        }
        Some(Self(Rational::from((
            Integer::from_str_radix(n, 10).ok()?,
            den,
        ))))
    }

    /// The numerator in lowest terms (with the sign of `self`).
    pub fn numerator(&self) -> ZZ {
        ZZ(self.0.numer().clone())
    }

    /// The denominator in lowest terms: always positive.
    pub fn denominator(&self) -> ZZ {
        ZZ(self.0.denom().clone())
    }

    /// This rational as an integer, or `None` if it is not one.
    pub fn to_zz(&self) -> Option<ZZ> {
        if self.is_integer() {
            Some(ZZ(self.0.numer().clone()))
        } else {
            None
        }
    }

    /// This rational as an `i64`, or `None` if it is not an integer or
    /// is out of range.
    pub fn to_i64(&self) -> Option<i64> {
        self.to_zz().and_then(|z| z.to_i64())
    }

    fn add_ref(&self, other: &Self) -> Self {
        Self(Rational::from(&self.0 + &other.0))
    }

    fn sub_ref(&self, other: &Self) -> Self {
        Self(Rational::from(&self.0 - &other.0))
    }

    fn mul_ref(&self, other: &Self) -> Self {
        Self(Rational::from(&self.0 * &other.0))
    }

    fn div_ref(&self, other: &Self) -> Self {
        Self(Rational::from(&self.0 / &other.0))
    }

    fn neg_ref(&self) -> Self {
        Self(Rational::from(-&self.0))
    }

    /// The absolute value `|self|`.
    pub fn abs(&self) -> Self {
        Self(self.0.clone().abs())
    }

    /// The reciprocal `1 / self`.
    ///
    /// # Panics
    ///
    /// Panics if `self` is zero.
    pub fn inverse(&self) -> Self {
        Self(self.0.clone().recip())
    }

    /// The greatest integer at most `self`: `floor(self)`.
    pub fn floor(&self) -> ZZ {
        let num = self.0.numer().clone();
        let den = self.0.denom().clone();
        let (q, _) = num.div_rem_floor(den);
        ZZ(q)
    }

    /// The least integer at least `self`: `ceil(self)`.
    pub fn ceiling(&self) -> ZZ {
        // ceil(a/b) = -floor(-a/b)
        let num = Integer::from(-self.0.numer());
        let den = self.0.denom().clone();
        let (q, _) = num.div_rem_floor(den);
        ZZ(-q)
    }

    /// `self` raised to the power `n` (with `self^0 = 1`).
    pub fn exp(&self, n: u32) -> Self {
        Self(self.0.clone().pow(n))
    }

    /// Greatest common divisor of rationals: the largest `g` such that
    /// `self / g` and `other / g` are both integers. Always nonnegative;
    /// `gcd(0, 0) = 0`.
    pub fn gcd(&self, other: &Self) -> Self {
        if self.is_zero() {
            return other.abs();
        }
        if other.is_zero() {
            return self.abs();
        }
        // gcd(a/b, c/d) = gcd(a*d, c*b) / (b*d)
        let ad = ZZ(Integer::from(self.0.numer() * other.0.denom()));
        let cb = ZZ(Integer::from(other.0.numer() * self.0.denom()));
        let n = ad.gcd(&cb);
        // A product of denominators, so nonzero.
        let d = Integer::from(self.0.denom() * other.0.denom());
        Self(Rational::from((n.0, d)))
    }

    /// Least common multiple of rationals: the smallest positive `l` such
    /// that `l / self` and `l / other` are both integers. Always
    /// nonnegative; `lcm(a, 0) = 0`.
    pub fn lcm(&self, other: &Self) -> Self {
        if self.is_zero() || other.is_zero() {
            return Self::zero();
        }
        (self * other).abs().div_ref(&self.gcd(other))
    }

    /// Is this rational `0`?
    pub fn is_zero(&self) -> bool {
        self.0.cmp0() == Ordering::Equal
    }

    /// Is this rational greater than `0`?
    pub fn is_positive(&self) -> bool {
        self.0.cmp0() == Ordering::Greater
    }

    /// Is this rational less than `0`?
    pub fn is_negative(&self) -> bool {
        self.0.cmp0() == Ordering::Less
    }

    /// Is this rational an integer?
    pub fn is_integer(&self) -> bool {
        self.0.denom().cmp0() == Ordering::Greater && self.0.denom().to_i32() == Some(1)
    }
}

impl PartialOrd for QQ {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

impl Ord for QQ {
    fn cmp(&self, other: &Self) -> Ordering {
        self.0.cmp(&other.0)
    }
}

impl fmt::Display for QQ {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        if self.is_integer() {
            write!(f, "{}", self.0.numer())
        } else {
            write!(f, "{}/{}", self.0.numer(), self.0.denom())
        }
    }
}

impl From<i64> for QQ {
    fn from(n: i64) -> Self {
        Self::of_i64(n)
    }
}

impl From<ZZ> for QQ {
    fn from(z: ZZ) -> Self {
        Self(Rational::from(z.0))
    }
}
