//! Cached free-variable information.
//!
//! Every interned expression node records the types of its free de Bruijn
//! variables, so that "which variables are free, and with which types" and
//! "is any variable used at two types" are answered without traversing the
//! expression.
//!
//! The information is a list of `(index, type)` pairs sorted by index. Lists
//! are hash-consed in a [`VarTable`], and a node refers to one through a
//! [`Vars`] view: a suffix of an interned list whose stored indices are
//! offset by a `base`. Moving under a binder drops index 0 and decrements the
//! rest, which for a view is O(1): advance past the entry for index 0 (if
//! any) and increment `base`. Combining children merges their lists, in time
//! linear in their total length (up to a log factor in the number of
//! distinct lists); a closed child contributes nothing, and children that
//! share one list are merged for free. Lists stay short in practice: a free
//! variable of a subexpression is either bound by an enclosing quantifier or
//! free in the whole expression.
//!
//! Flat lists are a deliberate first choice, to be revisited by profiling.
//! A persistent (tree-shaped, shared) representation would make long chains
//! of nodes over many free variables cheaper, at a constant-factor cost on
//! the common small cases.

use std::fmt;
use std::sync::Arc;

use hashbrown::HashMap;

use super::types::TypFo;

/// The type(s) at which one free variable occurs.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub(crate) enum VarTyp {
    /// Every occurrence has this type.
    One(TypFo),
    /// Occurrences have (at least) these two different types.
    Conflict(TypFo, TypFo),
}

impl VarTyp {
    fn join(self, other: Self) -> Self {
        match (self, other) {
            (Self::One(a), Self::One(b)) if a == b => self,
            (Self::One(a), Self::One(b)) => Self::Conflict(a, b),
            (c @ Self::Conflict(..), _) | (_, c @ Self::Conflict(..)) => c,
        }
    }
}

/// Error for an expression whose de Bruijn variables are used inconsistently.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum VarTypeError {
    /// Free variable `index` occurs with two different types.
    Conflict {
        /// The variable's de Bruijn index, relative to the checked
        /// expression.
        index: u32,
        /// One type at which the variable occurs.
        first: TypFo,
        /// Another, different type at which it occurs.
        second: TypFo,
    },
    /// A quantifier binds a variable of type `expected`, but its body uses
    /// that variable at type `found`.
    Binder {
        /// The type the quantifier binds.
        expected: TypFo,
        /// The type at which the body uses the bound variable.
        found: TypFo,
    },
}

impl fmt::Display for VarTypeError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            VarTypeError::Conflict {
                index,
                first,
                second,
            } => write!(
                f,
                "variable #{index} is used with types {first} and {second}"
            ),
            VarTypeError::Binder { expected, found } => write!(
                f,
                "quantifier binds a variable of type {expected}, but its body uses it at type {found}"
            ),
        }
    }
}

impl std::error::Error for VarTypeError {}

/// An interned, sorted, duplicate-free list of `(index, type)` pairs.
type Entries = Arc<[(u32, VarTyp)]>;

#[derive(Debug)]
struct List {
    entries: Entries,
    /// Position of the last `Conflict` entry, so a view can tell in O(1)
    /// whether it contains one.
    last_conflict: Option<usize>,
}

/// A node's free variables: entries `pos..` of interned list `list`, where
/// a stored index `i` stands for variable `i - base`.
///
/// Invariant: every view with no entries is [`Vars::EMPTY`], and every
/// stored index in a view is at least `base`.
#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Debug)]
pub(crate) struct Vars {
    list: u32,
    pos: u32,
    base: u32,
}

impl Vars {
    /// No free variables.
    pub(crate) const EMPTY: Vars = Vars {
        list: 0,
        pos: 0,
        base: 0,
    };

    pub(crate) fn is_empty(self) -> bool {
        self == Self::EMPTY
    }
}

/// Hash-consing table of free-variable lists.
#[derive(Debug)]
pub(crate) struct VarTable {
    lists: Vec<List>,
    ids: HashMap<Entries, u32>,
}

impl Default for VarTable {
    fn default() -> Self {
        let empty: Entries = Arc::from([]);
        VarTable {
            lists: vec![List {
                entries: empty.clone(),
                last_conflict: None,
            }],
            ids: HashMap::from([(empty, 0)]),
        }
    }
}

impl VarTable {
    fn intern(&mut self, entries: Vec<(u32, VarTyp)>) -> Vars {
        if entries.is_empty() {
            return Vars::EMPTY;
        }
        let entries: Entries = entries.into();
        let list = match self.ids.get(&entries) {
            Some(&id) => id,
            None => {
                #[expect(
                    clippy::expect_used,
                    reason = "there are fewer lists than nodes, which are capped at u32::MAX"
                )]
                let id = u32::try_from(self.lists.len()).expect("too many variable lists");
                let last_conflict = entries
                    .iter()
                    .rposition(|(_, t)| matches!(t, VarTyp::Conflict(..)));
                self.lists.push(List {
                    entries: entries.clone(),
                    last_conflict,
                });
                self.ids.insert(entries, id);
                id
            }
        };
        Vars {
            list,
            pos: 0,
            base: 0,
        }
    }

    fn list(&self, vars: Vars) -> &List {
        #[expect(
            clippy::indexing_slicing,
            reason = "a `Vars` is only created by this table, with a valid list id"
        )]
        &self.lists[vars.list as usize]
    }

    /// The entries of `vars`, with stored (not adjusted) indices.
    fn raw(&self, vars: Vars) -> &[(u32, VarTyp)] {
        self.list(vars)
            .entries
            .get(vars.pos as usize..)
            .unwrap_or(&[])
    }

    /// The free variables of `vars`, by increasing index.
    pub(crate) fn iter(&self, vars: Vars) -> impl Iterator<Item = (u32, VarTyp)> + '_ {
        self.raw(vars).iter().map(move |&(i, t)| (i - vars.base, t))
    }

    /// The free variables of the single variable `index` of type `typ`.
    pub(crate) fn var(&mut self, index: u32, typ: TypFo) -> Vars {
        self.intern(vec![(index, VarTyp::One(typ))])
    }

    /// The free variables of a node whose children have free variables
    /// `parts`.
    pub(crate) fn union(&mut self, parts: &[Vars]) -> Vars {
        let mut distinct: Vec<Vars> = parts.iter().copied().filter(|v| !v.is_empty()).collect();
        distinct.sort_unstable();
        distinct.dedup();
        match distinct.as_slice() {
            [] => Vars::EMPTY,
            [v] => *v,
            _ => {
                let mut all: Vec<(u32, VarTyp)> =
                    distinct.iter().flat_map(|&v| self.iter(v)).collect();
                all.sort_by_key(|&(i, _)| i);
                let mut merged: Vec<(u32, VarTyp)> = Vec::with_capacity(all.len());
                for (i, t) in all {
                    match merged.last_mut() {
                        Some((j, u)) if *j == i => *u = u.join(t),
                        _ => merged.push((i, t)),
                    }
                }
                self.intern(merged)
            }
        }
    }

    /// Split the free variables of a quantifier's body into the bound
    /// variable (index 0), if it occurs, and the free variables of the
    /// quantified formula.
    pub(crate) fn bind(&self, body: Vars) -> (Option<VarTyp>, Vars) {
        let (bound, rest) = match self.raw(body) {
            [(i, t), rest @ ..] if *i == body.base => (Some(*t), rest),
            rest => (None, rest),
        };
        if rest.is_empty() {
            return (bound, Vars::EMPTY);
        }
        let skipped = u32::from(bound.is_some());
        // Neither overflows: `rest` is a nonempty suffix of a list of
        // distinct indices that are all at least `base`, and its first
        // index exceeds `base`.
        (
            bound,
            Vars {
                list: body.list,
                pos: body.pos + skipped,
                base: body.base + 1,
            },
        )
    }

    /// The first variable of `vars` that occurs at two types, if any.
    pub(crate) fn conflict(&self, vars: Vars) -> Option<VarTypeError> {
        let last = self.list(vars).last_conflict?;
        if last < vars.pos as usize {
            return None;
        }
        self.iter(vars).find_map(|(index, t)| match t {
            VarTyp::Conflict(first, second) => Some(VarTypeError::Conflict {
                index,
                first,
                second,
            }),
            VarTyp::One(_) => None,
        })
    }

    /// The first variable of `sub` that is not a free variable of `sup` at
    /// the same type, if any. (A variable that already has conflicting
    /// types in `sup` may have any types in `sub`.)
    pub(crate) fn not_contained(&self, sub: Vars, sup: Vars) -> Option<u32> {
        if sub.is_empty() || sub == sup {
            return None;
        }
        let mut sup = self.iter(sup).peekable();
        for (i, t) in self.iter(sub) {
            while sup.next_if(|&(j, _)| j < i).is_some() {}
            if sup.next_if(|&(j, u)| j == i && u.join(t) == u).is_none() {
                return Some(i);
            }
        }
        None
    }
}
