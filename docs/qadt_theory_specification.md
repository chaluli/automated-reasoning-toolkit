# Theoretical Specification: The Decidable Quantified Algebraic Data Type Fragment ($\mathcal{L}_{\text{QADT}}$)

## Abstract & Scope

This specification establishes the formal theoretical foundations of the **Decidable Quantified Algebraic Data Type Fragment** ($\mathcal{L}_{\text{QADT}}$), implemented within the [`automated-reasoning-toolkit`](file:///Users/willmitchell/Desktop/Formal%20Methods%20Research/Research%20Playground/automated-reasoning-toolkit). The theory extends the SMT-LIB v2.7 standard theory of Algebraic Data Types ($\mathcal{T}_{DT}$) with universally quantified inductive variables and algebraic catamorphisms, while strictly enforcing syntactic guardrails that guarantee decidability, finite-image model-guided selection, and strong politeness.

---

## 1. Signature & Semantics

### 1.1 Signature Definition
A **QADT Signature** is a many-sorted signature $\Sigma_{\text{QADT}} = (S, \mathcal{C}, \mathcal{S}, \mathcal{P}, \mathcal{M})$, where:
1. **Sorts ($S$):** $S = S_{\text{base}} \cup S_{\text{ADT}}$, where:
   - $S_{\text{base}} = \{ \text{Int}, \text{Real}, \text{Bool} \}$ are standard background theory sorts ($T_{\mathbb{Z}}, T_{\mathbb{Q}}$).
   - $S_{\text{ADT}} = \{ \tau_1, \dots, \tau_k \}$ is a finite set of inductive algebraic data type sorts.
2. **Constructors ($\mathcal{C}$):** For each sort $\tau \in S_{\text{ADT}}$, a finite set of constructors $\mathcal{C}_\tau = \{ C_1, \dots, C_m \}$ with arities $C_i: \sigma_{i,1} \times \dots \times \sigma_{i,k_i} \to \tau$, where $\sigma_{i,j} \in S$.
3. **Selectors ($\mathcal{S}$):** For each constructor $C_i \in \mathcal{C}_\tau$ with $k_i > 0$, selector symbols $\mathcal{S}_{C_i} = \{ s_{i,1}, \dots, s_{i,k_i} \}$ where $s_{i,j}: \tau \to \sigma_{i,j}$.
4. **Testers ($\mathcal{P}$):** For each constructor $C_i \in \mathcal{C}_\tau$, a nullary-boolean tester symbol $\text{is-}C_i: \tau \to \text{Bool}$.
5. **Catamorphisms ($\mathcal{M}$):** A finite set of unary homomorphisms $\mu: \tau \to \text{Int}$ (or $\text{Real}$) registered with $\text{CatamorphismKind} = \text{MonotoneAdditive}$.

### 1.2 Initial Term Algebra Semantics ($\mathcal{T}(\Omega)$)
Formulas in $\mathcal{L}_{\text{QADT}}$ are interpreted over the initial term algebra $\mathcal{R} \cong \mathcal{T}(\Omega)$:
* **Injectivity & Disjointness:**
  $$\forall \vec{u}, \vec{v}.\; C_i(\vec{u}) \approx C_j(\vec{v}) \iff (i = j \;\land\; \bigwedge_{l=1}^{k_i} u_l \approx v_l)$$
* **Exhaustiveness:**
  $$\forall x:\tau.\; \bigvee_{i=1}^m \text{is-}C_i(x)$$
* **Selector Inversion:**
  $$\forall \vec{u}.\; s_{i,j}(C_i(u_1, \dots, u_{k_i})) \approx u_j$$
  For $l \neq i$, selector $s_{i,j}$ applied outside its constructor domain evaluates to a designated out-of-domain term $t_{\tau}^{\sigma_{i,j}}$, preserving sort soundness.
* **Well-Foundedness:**
  Each sort $\tau \in S_{\text{ADT}}$ must possess at least one non-recursive constructor $C_{\text{base}}: \sigma_1 \times \dots \times \sigma_p \to \tau$ where no $\sigma_j$ recursively depends on $\tau$.
* **Acyclicity (Occurs-Check):**
  For any term $t$ containing $x$ as a strict subterm, $x \not\approx t$.

---

## 2. Formal Grammar of $\mathcal{L}_{\text{QADT}}$

Formulas in $\mathcal{L}_{\text{QADT}}$ are restricted to prenex normal form with an $\exists^* \forall^*$ quantifier prefix:

$$\Phi \Coloneqq \exists \vec{y}.\, \forall \vec{x}.\, \Psi(\vec{y}, \vec{x})$$

where $\vec{y}$ are existential variables, $\vec{x} = (x_1:\tau_1, \dots, x_n:\tau_n)$ are universally quantified variables, and $\Psi$ is a quantifier-free matrix conforming to the following BNF:

```bnf
<Formula>    ::= <Atom> 
               | "not" <Formula> 
               | <Formula> "and" <Formula> 
               | <Formula> "or" <Formula> 
               | "ite" <Formula> <Formula> <Formula>

<Atom>       ::= <AdtTester> 
               | <ArithAtom> 
               | <ArrEqAtom> 
               | <UninterpAtom>

<AdtTester>  ::= "is-" Constructor "(" <AdtTerm> ")"

<ArithAtom>  ::= <ArithExpr> ("=" | "<=" | "<" | ">=" | ">") <ArithExpr>

<ArithExpr>  ::= <Constant> 
               | <ArithVar> 
               | <Catamorphism> "(" <AdtTerm> ")" 
               | <Selector> "(" <AdtTerm> ")"      /* when selector returns Int/Real */
               | <ArithExpr> ("+" | "-" | "*") <ArithExpr>
               | "ite" <Formula> <ArithExpr> <ArithExpr>

<AdtTerm>    ::= <AdtConst> 
               | <AdtExistentialVar>
               | <AdtUniversalVar>                  /* only under Selector, Tester, or Cata */
               | <Constructor> "(" <Expr>* ")"     /* Generative constructor: NO universals */
               | <Selector> "(" <AdtTerm> ")"
               | "ite" <Formula> <AdtTerm> <AdtTerm>
```

### 2.1 Syntactic Stratification Rules
For every universally quantified ADT variable $x_i \in \vec{x}$:
1. **Tester Occurrence:** $x_i$ may occur as the argument to a tester: $\text{is-}C(x_i)$.
2. **Selector Occurrence:** $x_i$ may occur as the root of a selector path: $s_k(\dots(s_1(x_i))\dots)$.
3. **Catamorphic Occurrence:** $x_i$ may occur as the argument to a registered monotone additive catamorphism: $\mu(x_i)$.
4. **Constructor Prohibition:** $x_i$ must **never** occur as a direct or indirect argument to a generative constructor: $C(\dots, x_i, \dots)$ is **strictly forbidden**.

---

## 3. The Six Named Theoretical Restrictions

To preserve decidability and prevent reductions to undecidable problems, the fragment enforces six named restrictions validated by [`validate_adt_fragment`](file:///Users/willmitchell/Desktop/Formal%20Methods%20Research/Research%20Playground/automated-reasoning-toolkit/src/qadt/selection.rs):

### Restriction 1: Unary Catamorphic Restriction (Word Equations)
* **Statement:** Relational equalities or linear combinations between catamorphisms of **distinct** universal variables are prohibited:
  $$\forall x_1, x_2:\tau.\; \mu(x_1) \approx \mu(x_2) \implies \bot \quad (\text{rejected if } x_1 \not\equiv x_2)$$
* **Theoretical Justification:** Equating catamorphic measures across distinct universal variables (e.g. $\text{len}(x) \approx \text{len}(y)$) allows encoding word equations over free monoids and Post Correspondence Problem (PCP) instances (Kröning et al., 2017).

### Restriction 2: No Foreign Measure Coupling
* **Statement:** An ADT catamorphism on a universal variable cannot be equated to or coupled with an uninterpreted function or foreign theory measure:
  $$\forall x:\tau.\; \mu(x) \approx \text{card}(S) \quad \text{or} \quad \mu(x) \approx f(y) \implies \bot$$
* **Theoretical Justification:** Coupling catamorphic valuations with foreign theory measures (such as set cardinality or uninterpreted arithmetic transforms) violates Nelson-Oppen theory combination conditions, producing undecidable cross-theory feedback loops.

### Restriction 3: No Functional Escape / Hidden Recursion
* **Statement:** Universal ADT variables must never appear as arguments to uninterpreted function symbols or macro visitors:
  $$\forall x:\tau.\; f(x) \implies \bot \quad (\text{for uninterpreted } f)$$
* **Theoretical Justification:** Uninterpreted function symbols over inductive structures can encode arbitrary recursive traversal functions, bypassing the bounded selector read-set invariant $\mathcal{R}$ of Bradley et al. (CAV 2006, Theorem 4).

### Restriction 4: Unary Variable Structural Restriction
* **Statement:** Uninterpreted relational predicates cannot relate multiple universal ADT variables:
  $$\forall x_1, x_2:\tau.\; R(x_1, x_2) \implies \bot$$
* **Theoretical Justification:** Binary structural relations across universal variables can assert tree isomorphism, bisimulation, or language equivalence, which are known to be undecidable or non-elementary over recursive term algebras (Kostyukov et al.).

### Restriction 5: Monotone Additive Catamorphisms Only
* **Statement:** All registered catamorphisms $\mu: \tau \to \mathbb{Z}$ must satisfy:
  $$\mu(C_i(u_1, \dots, u_{k_i})) = w_{C_i} + \sum_{j \in \text{Rec}(C_i)} \mu(u_j), \quad \text{where } w_{C_i} \ge 0 \text{ and } w_{C_{\text{base}}} = 0$$
  with strict positivity $w_{C_i} > 0$ for recursive constructors.
* **Theoretical Justification:** Non-monotone catamorphisms (e.g., parity, alternating signs) break the finite-witness property and smoothness required for decision procedures (Suter, Dotta, & Kuncak, 2010). Monotone additive catamorphisms ensure that preimages $\mu^{-1}(k)$ are finite.

### Restriction 6: Prefix Alternation Barrier
* **Statement:** Quantifier prefixes must strictly adhere to $\exists^* \forall^*$. Nested existential quantifiers under universals ($\exists^* \forall^* \exists^*$) are strictly prohibited:
  $$\forall x.\, \exists y.\, \varphi(x, y) \implies \bot$$
* **Theoretical Justification:** First-order theories of term algebras with quantifier alternation ($\forall \exists$) are undecidable in the presence of catamorphisms and Presburger arithmetic, and non-elementary in the pure ADT theory.

---

## 4. SMT-LIB 2.7 Alignment & Strong Politeness

### 4.1 Ambient Theory
The base algebraic data type theory $\mathcal{T}_{DT}$ corresponds to the official **SMT-LIB v2.7** standard. As established by Barrett, Tinelli, Sheng et al., $\mathcal{T}_{DT}$ satisfies:
1. **Stable Infiniteness:** Every satisfiable quantifier-free formula has a model of infinite cardinality.
2. **Strong Politeness:** There exists a computable witness function that guarantees smooth, finite-cardinality model extensions.

### 4.2 Conservative Extension & Finite Witness Property
Under Restrictions 1–6:
* The read set $\mathcal{R}(x, \Psi)$ contains finitely many selector paths $p \in \mathcal{S}^*$.
* The boundary set $\mathcal{B}(x, \Psi)$ contains finitely many tester constraints.
* The selection function $\text{select}_{ADT}(M, x, \Psi)$ constructs a witness term $w \in \mathcal{T}(\Omega)$ whose depth is bounded by $\max_{p \in \mathcal{R}} |p| + 1$, with all unread recursive branches capped by the base constructor $C_{\text{base}}$.
* **Finite-Image Theorem:** For any formula $\Psi$ satisfying Restrictions 1–6, the image of $\text{select}_{ADT}$ over all candidate models $M$ is finite:
  $$|\{ \text{select}_{ADT}(M, x, \Psi) \mid M \models \text{SAT} \}| < \infty$$
* Consequently, the quantifier-elimination / model-selection loop terminates in finite steps, providing a sound, complete, and conservative extension of standard SMT-LIB ADT decision procedures.
