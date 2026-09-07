; Limit 6: Quantifier alternation beyond exists* forall*
(set-logic ALL)
(declare-datatypes ((IntList 0)) (
  ((null)
   (cons (car Int) (cdr IntList)))
))
(assert (forall ((l IntList)) (exists ((y Int)) (> y (car l)))))
(check-sat)
