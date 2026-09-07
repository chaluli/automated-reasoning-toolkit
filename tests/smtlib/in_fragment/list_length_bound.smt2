(set-logic ALL)
(declare-datatypes ((IntList 0)) (
  ((null)
   (cons (car Int) (cdr IntList)))
))
(declare-fun len (IntList) Int)
(assert (forall ((l IntList)) (=> ((_ is null) l) (= (len l) 0))))
(check-sat)
