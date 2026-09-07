(set-logic ALL)
(declare-datatypes ((Tree 0) (TreeList 0)) (
  ((leaf) (node (value Int) (children TreeList)))
  ((nil) (cons (head Tree) (tail TreeList)))
))
(declare-fun size (Tree) Int)
(assert (forall ((t Tree)) (=> ((_ is leaf) t) (= (size t) 0))))
(check-sat)
