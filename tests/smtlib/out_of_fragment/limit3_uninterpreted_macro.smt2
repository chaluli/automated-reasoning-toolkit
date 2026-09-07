; Limit 3: Uninterpreted function/macro visitor over universal ADT variable
(set-logic ALL)
(declare-datatypes ((IntList 0)) (
  ((null)
   (cons (car Int) (cdr IntList)))
))
(declare-fun visit (IntList) IntList)
(assert (forall ((l IntList)) ((_ is cons) (visit l))))
(check-sat)
