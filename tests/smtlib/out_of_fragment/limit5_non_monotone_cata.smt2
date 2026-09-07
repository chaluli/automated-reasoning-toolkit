; Limit 5: Non-monotone catamorphism breaking politeness
(set-logic ALL)
(declare-datatypes ((IntList 0)) (
  ((null)
   (cons (car Int) (cdr IntList)))
))
(declare-fun parity (IntList) Int)
(assert (forall ((l IntList)) (>= (parity l) 0)))
(check-sat)
