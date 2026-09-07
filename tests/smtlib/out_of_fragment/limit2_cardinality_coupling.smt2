; Limit 2: Heterogeneous coupling between ADT catamorphism and foreign theory measure
(set-logic ALL)
(declare-datatypes ((IntList 0)) (
  ((null)
   (cons (car Int) (cdr IntList)))
))
(declare-fun len (IntList) Int)
(declare-fun card (Int) Int)
(assert (forall ((l IntList)) (= (len l) (card 42))))
(check-sat)
