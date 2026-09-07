; Limit 4: Cross-variable relational predicate over universal ADT variables
(set-logic ALL)
(declare-datatypes ((Tree 0)) (
  ((leaf)
   (node (val Int) (left Tree) (right Tree)))
))
(declare-fun isomorphic (Tree Tree) Bool)
(assert (forall ((t1 Tree) (t2 Tree)) (isomorphic t1 t2)))
(check-sat)
