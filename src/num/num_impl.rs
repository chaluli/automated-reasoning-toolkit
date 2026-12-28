//! Arithmetic backend on the pure-Rust `num-bigint` and `num-rational`
//! crates (the default `num-backend` feature).

use num_bigint::BigInt;
use num_integer::Integer;
use num_rational::BigRational;
use num_traits::{One, Signed, ToPrimitive, Zero};
use std::fmt;

/// Unbounded integers.
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct ZZ(BigInt);

impl_arith_ops!(ZZ);

impl ZZ {
    /// The integer `0`.
    pub fn zero() -> Self {
        Self(BigInt::zero())
    }

    /// The integer `1`.
    pub fn one() -> Self {
        Self(BigInt::one())
    }

    /// The integer `n`.
    pub fn of_i64(n: i64) -> Self {
        Self(BigInt::from(n))
    }

    /// Parse a decimal integer: an optional sign (`+` or `-`) followed by
    /// one or more ASCII digits, with no whitespace. Returns `None` for any
    /// other input.
    pub fn of_string(s: &str) -> Option<Self> {
        if !super::is_decimal(s, true) {
            return None;
        }
        s.parse::<BigInt>().ok().map(Self)
    }

    /// This integer as an `i64`, or `None` if it is out of range.
    pub fn to_i64(&self) -> Option<i64> {
        self.0.to_i64()
    }

    fn add_ref(&self, other: &Self) -> Self {
        Self(&self.0 + &other.0)
    }

    fn sub_ref(&self, other: &Self) -> Self {
        Self(&self.0 - &other.0)
    }

    fn mul_ref(&self, other: &Self) -> Self {
        Self(&self.0 * &other.0)
    }

    fn neg_ref(&self) -> Self {
        Self(-&self.0)
    }

    /// The absolute value `|self|`.
    pub fn abs(&self) -> Self {
        Self(self.0.abs())
    }

    /// The quotient rounded toward negative infinity; the primitive behind
    /// [`ZZ::idiv`].
    ///
    /// # Panics
    ///
    /// Panics if `other` is zero.
    pub(crate) fn div_floor(&self, other: &Self) -> Self {
        Self(self.0.div_floor(&other.0))
    }

    /// Greatest common divisor. Always nonnegative; `gcd(0, 0) = 0`.
    pub fn gcd(&self, other: &Self) -> Self {
        Self(self.0.gcd(&other.0))
    }

    /// Least common multiple. Always nonnegative; `lcm(a, 0) = 0`.
    pub fn lcm(&self, other: &Self) -> Self {
        Self(self.0.lcm(&other.0))
    }

    /// Is this integer `0`?
    pub fn is_zero(&self) -> bool {
        self.0.is_zero()
    }

    /// Is this integer greater than `0`?
    pub fn is_positive(&self) -> bool {
        self.0.is_positive()
    }

    /// Is this integer less than `0`?
    pub fn is_negative(&self) -> bool {
        self.0.is_negative()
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
pub struct QQ(BigRational);

impl_arith_ops!(QQ);
impl_div_op!(QQ);

impl QQ {
    /// The rational `0`.
    pub fn zero() -> Self {
        Self(BigRational::zero())
    }

    /// The rational `1`.
    pub fn one() -> Self {
        Self(BigRational::one())
    }

    /// The rational `n`.
    pub fn of_i64(n: i64) -> Self {
        Self(BigRational::from(BigInt::from(n)))
    }

    /// The integer `z` as a rational.
    pub fn of_zz(z: &ZZ) -> Self {
        Self(BigRational::from(z.0.clone()))
    }

    /// The fraction `num / den`, or `None` if `den` is zero.
    pub fn of_frac(num: i64, den: i64) -> Option<Self> {
        (den != 0).then(|| Self(BigRational::new(BigInt::from(num), BigInt::from(den))))
    }

    /// The fraction `num / den`, or `None` if `den` is zero.
    pub fn of_zz_frac(num: &ZZ, den: &ZZ) -> Option<Self> {
        (!den.is_zero()).then(|| Self(BigRational::new(num.0.clone(), den.0.clone())))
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
        let den = d.parse::<BigInt>().ok()?;
        if den.is_zero() {
            return None;
        }
        Some(Self(BigRational::new(n.parse::<BigInt>().ok()?, den)))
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
        if self.0.is_integer() {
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
        Self(&self.0 + &other.0)
    }

    fn sub_ref(&self, other: &Self) -> Self {
        Self(&self.0 - &other.0)
    }

    fn mul_ref(&self, other: &Self) -> Self {
        Self(&self.0 * &other.0)
    }

    fn div_ref(&self, other: &Self) -> Self {
        Self(&self.0 / &other.0)
    }

    fn neg_ref(&self) -> Self {
        Self(-&self.0)
    }

    /// The absolute value `|self|`.
    pub fn abs(&self) -> Self {
        Self(self.0.abs())
    }

    /// The reciprocal `1 / self`.
    ///
    /// # Panics
    ///
    /// Panics if `self` is zero.
    pub fn inverse(&self) -> Self {
        Self(self.0.recip())
    }

    /// The greatest integer at most `self`: `floor(self)`.
    pub fn floor(&self) -> ZZ {
        ZZ(self.0.floor().numer().clone())
    }

    /// The least integer at least `self`: `ceil(self)`.
    pub fn ceiling(&self) -> ZZ {
        ZZ(self.0.ceil().numer().clone())
    }

    /// `self` raised to the power `n` (with `self^0 = 1`).
    pub fn exp(&self, n: u32) -> Self {
        Self(num_traits::pow::Pow::pow(&self.0, n as usize))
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
        let n = ZZ(self.0.numer() * other.0.denom()).gcd(&ZZ(other.0.numer() * self.0.denom()));
        // A product of denominators, so nonzero.
        let d = self.0.denom() * other.0.denom();
        Self(BigRational::new(n.0, d))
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
        self.0.is_zero()
    }

    /// Is this rational greater than `0`?
    pub fn is_positive(&self) -> bool {
        self.0.is_positive()
    }

    /// Is this rational less than `0`?
    pub fn is_negative(&self) -> bool {
        self.0.is_negative()
    }

    /// Is this rational an integer?
    pub fn is_integer(&self) -> bool {
        self.0.is_integer()
    }
}

impl PartialOrd for QQ {
    fn partial_cmp(&self, other: &Self) -> Option<std::cmp::Ordering> {
        Some(self.cmp(other))
    }
}

impl Ord for QQ {
    fn cmp(&self, other: &Self) -> std::cmp::Ordering {
        self.0.cmp(&other.0)
    }
}

impl fmt::Display for QQ {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        if self.0.is_integer() {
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
        Self(BigRational::from(z.0))
    }
}
