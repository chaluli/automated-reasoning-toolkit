(set-logic ALL)
(declare-datatypes ((ExprAST 0)) (
  ((val (n Int))
   (add (left ExprAST) (right ExprAST))
   (neg (sub ExprAST)))
))
(declare-fun depth (ExprAST) Int)
(assert (forall ((e ExprAST)) (=> ((_ is val) e) (= (depth e) 1))))
(check-sat)
