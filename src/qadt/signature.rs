//! Signatures for Algebraic Data Types (ADTs).
//!
//! Grounded in the initial term algebra semantics $\mathcal{T}(\Omega)$ (Chikanian 2011),
//! an ADT signature $\Sigma = (S, \mathcal{C}, \mathcal{S}, \mathcal{P}, \mathcal{M})$ registers:
//! - Sorts $S$, including the inductive ADT carrier sort $\tau$ and element sorts.
//! - Constructors $\mathcal{C}$ with well-founded base cases $\mathcal{C}_{\text{base}}$.
//! - Operational selectors $\mathcal{S}$ satisfying $s_i^C(C(\vec{u})) \approx u_i$.
//! - Testers $\mathcal{P}$ recognizing constructor occurrences ($is\_C(C(\vec{u})) \approx \text{true}$).
//! - Catamorphic profiles $\mathcal{M}$ mapping unbounded terms to target theory carriers ($T_{\mathbb{Z}}, T_{\text{Bool}}$).

use std::collections::HashMap;
use std::fmt;

use crate::syntax::{Symbol, TypFo};

/// Errors encountered during ADT signature registration or validation.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum SignatureError {
    /// Sort mismatch or unregistered symbol.
    InvalidSymbol(Symbol),
    /// Duplicate declaration of constructor, selector, tester, or catamorphism.
    DuplicateSymbol(Symbol),
    /// Constructor arity does not match the provided selector count.
    ArityMismatch {
        constructor: Symbol,
        expected: usize,
        actual: usize,
    },
    /// The ADT sort violates the well-foundedness axiom (lacks a base constructor).
    NotWellFounded(Symbol),
}

impl fmt::Display for SignatureError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidSymbol(s) => write!(f, "invalid or unregistered symbol {s:?}"),
            Self::DuplicateSymbol(s) => write!(f, "duplicate symbol declaration {s:?}"),
            Self::ArityMismatch {
                constructor,
                expected,
                actual,
            } => write!(
                f,
                "constructor {constructor:?} expected {expected} arguments but got {actual} selectors"
            ),
            Self::NotWellFounded(s) => {
                write!(f, "ADT sort {s:?} is not well-founded (no base constructor)")
            }
        }
    }
}

impl std::error::Error for SignatureError {}

/// Declaration of a constructor in an ADT.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ConstructorDecl {
    /// Constructor symbol handle.
    pub symbol: Symbol,
    /// Human-readable constructor name (e.g., "cons", "null", "node", "leaf").
    pub name: String,
    /// Argument sorts.
    pub arg_types: Vec<TypFo>,
    /// Associated selectors, one per argument position.
    pub selectors: Vec<Symbol>,
    /// Associated tester predicate symbol recognizing this constructor (e.g., `is_cons`).
    pub tester: Symbol,
    /// Whether this constructor is a base case (contains no recursive ADT arguments).
    pub is_base: bool,
}

/// Declaration of an operational selector.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SelectorDecl {
    /// Selector symbol handle.
    pub symbol: Symbol,
    /// Selector name (e.g., "car", "cdr", "left", "right").
    pub name: String,
    /// The constructor from which this selector projects.
    pub constructor: Symbol,
    /// Zero-based index of the constructor argument selected.
    pub arg_index: usize,
    /// Result type produced by this selector.
    pub result_type: TypFo,
}

/// Declaration of a tester predicate.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TesterDecl {
    /// Tester symbol handle.
    pub symbol: Symbol,
    /// Tester name (e.g., "is_cons", "is_null", "is_node", "is_leaf").
    pub name: String,
    /// The constructor recognized by this tester.
    pub constructor: Symbol,
}

/// Classification of catamorphic measure profiles.
///
/// Grounded in Suter, Dotta, & Kuncak (2010) and Sheng, Ge, Reynolds, & Barrett (2020):
/// Monotone additive homomorphisms preserve SMT-LIB ADT theory strong politeness
/// and finite witness admissibility. Non-monotone or non-surjective metrics break smoothness.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum CatamorphismKind {
    /// Monotone additive homomorphism (e.g., length, size, height, weight).
    MonotoneAdditive,
    /// Non-monotone or pattern-counting metric (e.g., parity, alternating sign count).
    NonMonotone,
}

/// Declaration of a catamorphism profile ($\mu: \mathcal{T}(\Omega) \to \mathcal{M}_{\text{target}}$).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CatamorphismDecl {
    /// Catamorphism function symbol handle.
    pub symbol: Symbol,
    /// Catamorphism name (e.g., "length", "size", "sorted", "height").
    pub name: String,
    /// Target carrier sort in background theory (e.g., `TypFo::Int` or `TypFo::Bool`).
    pub target_sort: TypFo,
    /// Measure classification (monotone additive vs. non-monotone).
    pub kind: CatamorphismKind,
}

/// Complete signature for an Algebraic Data Type sort.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct AdtSignature {
    /// The ADT sort symbol.
    pub sort: Symbol,
    /// Sort name (e.g., "List", "Tree").
    pub name: String,
    /// Constructors declared for this sort.
    constructors: Vec<ConstructorDecl>,
    /// Map of selector symbol to selector metadata.
    selectors: HashMap<Symbol, SelectorDecl>,
    /// Map of tester symbol to tester metadata.
    testers: HashMap<Symbol, TesterDecl>,
    /// Map of catamorphism symbol to catamorphism metadata.
    catamorphisms: HashMap<Symbol, CatamorphismDecl>,
}

impl AdtSignature {
    /// Create a new, empty ADT signature for the given sort symbol.
    pub fn new(sort: Symbol, name: impl Into<String>) -> Self {
        Self {
            sort,
            name: name.into(),
            constructors: Vec::new(),
            selectors: HashMap::new(),
            testers: HashMap::new(),
            catamorphisms: HashMap::new(),
        }
    }

    /// Register a constructor along with its selectors and tester.
    ///
    /// # Invariants Enforced
    /// - `selectors.len() == arg_types.len()`.
    /// - `symbol`, `tester`, and all `selectors` must be distinct and previously unregistered.
    pub fn add_constructor(
        &mut self,
        symbol: Symbol,
        name: impl Into<String>,
        arg_types: Vec<TypFo>,
        selectors: Vec<(Symbol, String)>,
        tester: (Symbol, String),
    ) -> Result<(), SignatureError> {
        let constructor_name = name.into();
        let expected = arg_types.len();
        let actual = selectors.len();
        if expected != actual {
            return Err(SignatureError::ArityMismatch {
                constructor: symbol,
                expected,
                actual,
            });
        }

        if self.constructors.iter().any(|c| c.symbol == symbol) {
            return Err(SignatureError::DuplicateSymbol(symbol));
        }

        let (tester_sym, tester_name) = tester;
        if self.testers.contains_key(&tester_sym) {
            return Err(SignatureError::DuplicateSymbol(tester_sym));
        }

        // Check if constructor is a well-founded base constructor (no recursive ADT arguments).
        let adt_sort = TypFo::Adt(self.sort);
        let is_base = !arg_types.contains(&adt_sort);

        let mut selector_symbols = Vec::with_capacity(selectors.len());
        for (i, ((sel_sym, sel_name), &res_type)) in selectors.into_iter().zip(arg_types.iter()).enumerate() {
            if self.selectors.contains_key(&sel_sym) {
                return Err(SignatureError::DuplicateSymbol(sel_sym));
            }
            self.selectors.insert(
                sel_sym,
                SelectorDecl {
                    symbol: sel_sym,
                    name: sel_name,
                    constructor: symbol,
                    arg_index: i,
                    result_type: res_type,
                },
            );
            selector_symbols.push(sel_sym);
        }

        self.testers.insert(
            tester_sym,
            TesterDecl {
                symbol: tester_sym,
                name: tester_name,
                constructor: symbol,
            },
        );

        self.constructors.push(ConstructorDecl {
            symbol,
            name: constructor_name,
            arg_types,
            selectors: selector_symbols,
            tester: tester_sym,
            is_base,
        });

        Ok(())
    }

    /// Register an approved catamorphic profile (e.g. length, size, sorted) defaulting to monotone additive.
    pub fn add_catamorphism(
        &mut self,
        symbol: Symbol,
        name: impl Into<String>,
        target_sort: TypFo,
    ) -> Result<(), SignatureError> {
        self.add_catamorphism_with_kind(symbol, name, target_sort, CatamorphismKind::MonotoneAdditive)
    }

    /// Register a catamorphic profile with an explicit kind classification.
    pub fn add_catamorphism_with_kind(
        &mut self,
        symbol: Symbol,
        name: impl Into<String>,
        target_sort: TypFo,
        kind: CatamorphismKind,
    ) -> Result<(), SignatureError> {
        if self.catamorphisms.contains_key(&symbol) {
            return Err(SignatureError::DuplicateSymbol(symbol));
        }
        self.catamorphisms.insert(
            symbol,
            CatamorphismDecl {
                symbol,
                name: name.into(),
                target_sort,
                kind,
            },
        );
        Ok(())
    }

    /// Validates that the ADT sort is well-founded (possesses at least one base constructor).
    ///
    /// An ADT signature without a base constructor would induce non-terminating unrolling
    /// or infinite models (Chikanian 2011, §9.2).
    pub fn validate_well_founded(&self) -> Result<(), SignatureError> {
        if self.constructors.iter().any(|c| c.is_base) {
            Ok(())
        } else {
            Err(SignatureError::NotWellFounded(self.sort))
        }
    }

    /// Returns the slice of all declared constructors.
    pub fn constructors(&self) -> &[ConstructorDecl] {
        &self.constructors
    }

    /// Returns the canonical base constructor (first declared nullary/base constructor),
    /// or `None` if no base constructor exists.
    pub fn base_constructor(&self) -> Option<&ConstructorDecl> {
        self.constructors.iter().find(|c| c.is_base)
    }

    /// Find a constructor declaration by its symbol.
    pub fn get_constructor(&self, sym: Symbol) -> Option<&ConstructorDecl> {
        self.constructors.iter().find(|c| c.symbol == sym)
    }

    /// Find a selector declaration by its symbol.
    pub fn get_selector(&self, sym: Symbol) -> Option<&SelectorDecl> {
        self.selectors.get(&sym)
    }

    /// Find a tester declaration by its symbol.
    pub fn get_tester(&self, sym: Symbol) -> Option<&TesterDecl> {
        self.testers.get(&sym)
    }

    /// Find a catamorphism declaration by its symbol.
    pub fn get_catamorphism(&self, sym: Symbol) -> Option<&CatamorphismDecl> {
        self.catamorphisms.get(&sym)
    }

    /// Check if a symbol is a selector in this signature.
    pub fn is_selector(&self, sym: Symbol) -> bool {
        self.selectors.contains_key(&sym)
    }

    /// Check if a symbol is a tester in this signature.
    pub fn is_tester(&self, sym: Symbol) -> bool {
        self.testers.contains_key(&sym)
    }

    /// Check if a symbol is a catamorphism in this signature.
    pub fn is_catamorphism(&self, sym: Symbol) -> bool {
        self.catamorphisms.contains_key(&sym)
    }

    /// Return the constructor recognized by a tester symbol.
    pub fn constructor_of_tester(&self, tester: Symbol) -> Option<Symbol> {
        self.testers.get(&tester).map(|t| t.constructor)
    }

    /// Return the constructor and argument index for a selector symbol.
    pub fn constructor_of_selector(&self, selector: Symbol) -> Option<(Symbol, usize)> {
        self.selectors.get(&selector).map(|s| (s.constructor, s.arg_index))
    }
}
