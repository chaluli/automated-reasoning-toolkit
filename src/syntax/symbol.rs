//! Symbols: branded handles to the entries of a context's symbol table,
//! with ordered sets and maps over them.

use std::collections::{BTreeMap, BTreeSet};
use std::fmt;
use std::marker::PhantomData;

/// The brand that ties a handle to the [`Context`](super::Context) that
/// created it. Invariant in `'id`, so handles from different contexts have
/// incompatible types.
pub(crate) type Brand<'id> = PhantomData<fn(&'id ()) -> &'id ()>;

/// A symbol is a lightweight handle — an index into its context's symbol
/// table.
///
/// Symbols are created via [`Context::mk_symbol`](super::Context::mk_symbol)
/// and, like expressions, can only be used with the context that created
/// them.
#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct Symbol<'id>(pub(crate) u32, pub(crate) Brand<'id>);

impl Symbol<'_> {
    /// The symbol's index in its context's symbol table. Symbols are numbered
    /// from 0 in order of creation.
    pub fn index(self) -> u32 {
        self.0
    }
}

impl fmt::Debug for Symbol<'_> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "Symbol({})", self.0)
    }
}

/// An ordered set of symbols.
pub type SymbolSet<'id> = BTreeSet<Symbol<'id>>;

/// An ordered map from symbols to values.
pub type SymbolMap<'id, V> = BTreeMap<Symbol<'id>, V>;
