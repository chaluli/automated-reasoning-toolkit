; Limit 1: Relational equality between catamorphic outputs across distinct universal lists
(set-logic ALL)
(declare-datatypes ((IntList 0)) (
  ((null)
   (cons (car Int) (cdr IntList)))
))
(declare-fun len (IntList) Int)
(assert (forall ((l1 IntList) (l2 IntList)) (= (len l1) (len l2))))
(check-sat)
