//! Proptest strategies for `ZZ` and `QQ`, shared by tests across the crate.
//! Backend-independent: they use only the common `ZZ`/`QQ` API.

use proptest::prelude::*;

use super::{Rounding, QQ, ZZ};

/// Integers: mostly small (so that coincidences such as `a == b` or `a == 0`
/// are exercised) plus arbitrary 64-bit values (so that products leave the
/// machine-integer range).
pub(crate) fn zz() -> impl Strategy<Value = ZZ> {
    prop_oneof![3 => -10_i64..=10, 1 => any::<i64>()].prop_map(ZZ::of_i64)
}

pub(crate) fn nonzero_zz() -> impl Strategy<Value = ZZ> {
    zz().prop_filter("nonzero", |z| !z.is_zero())
}

/// `n / d` for a denominator known to be nonzero.
pub(crate) fn frac(n: i64, d: i64) -> QQ {
    #[expect(clippy::expect_used, reason = "test helper; callers pass d != 0")]
    QQ::of_frac(n, d).expect("frac: zero denominator")
}

/// Rationals, including zero and integers, with small and large parts.
pub(crate) fn qq() -> impl Strategy<Value = QQ> {
    prop_oneof![
        3 => (-10_i64..=10, 1_i64..=6).prop_map(|(n, d)| frac(n, d)),
        1 => (any::<i32>(), 1_i32..=i32::MAX)
            .prop_map(|(n, d)| frac(i64::from(n), i64::from(d))),
    ]
}

pub(crate) fn nonzero_qq() -> impl Strategy<Value = QQ> {
    qq().prop_filter("nonzero", |q| !q.is_zero())
}

/// Small rationals, for tests (such as matrix powers) where coefficient
/// growth would make large inputs slow.
pub(crate) fn small_qq() -> impl Strategy<Value = QQ> {
    (-3_i64..=3, 1_i64..=2).prop_map(|(n, d)| frac(n, d))
}

/// Every rounding mode.
pub(crate) fn rounding() -> impl Strategy<Value = Rounding> {
    prop_oneof![
        Just(Rounding::Truncate),
        Just(Rounding::Floor),
        Just(Rounding::Euclid),
    ]
}
