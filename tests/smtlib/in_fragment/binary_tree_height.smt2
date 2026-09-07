(set-logic ALL)
(declare-datatypes ((Tree 0)) (
  ((leaf)
   (node (val Int) (left Tree) (right Tree)))
))
(declare-fun height (Tree) Int)
(assert (forall ((t Tree)) (=> ((_ is leaf) t) (= (height t) 0))))
(check-sat)
