//! De Bruijn environments: [`Env`], a persistent random-access stack that
//! maps de Bruijn indices to values while traversing quantified formulas.

use std::rc::Rc;

/// A de Bruijn environment: a persistent random-access stack.
///
/// Used to traverse quantified formulas, mapping de Bruijn indices to values.
/// Implemented as a skew-binary random-access list with shared nodes, so
/// `push` and `clone` are O(1), `get` is O(log n) and `len` is O(log n);
/// pushing never changes an existing environment.
#[derive(Debug)]
pub struct Env<T> {
    /// Complete binary trees in increasing order of size (the first two may
    /// be equal), as a shared linked list.
    trees: Option<Rc<Cons<T>>>,
}

#[derive(Debug)]
struct Cons<T> {
    size: usize,
    tree: Rc<Node<T>>,
    next: Option<Rc<Cons<T>>>,
}

#[derive(Debug)]
enum Node<T> {
    Leaf(T),
    Branch(T, Rc<Node<T>>, Rc<Node<T>>),
}

impl<T> Clone for Env<T> {
    fn clone(&self) -> Self {
        Self {
            trees: self.trees.clone(),
        }
    }
}

impl<T> Default for Env<T> {
    fn default() -> Self {
        Self::empty()
    }
}

impl<T> Env<T> {
    /// Create an empty environment.
    pub fn empty() -> Self {
        Self { trees: None }
    }

    /// Push a value onto the front (binding de Bruijn index 0).
    pub fn push(&self, val: T) -> Self {
        // Skew-binary: if the first two trees have equal size, merge them
        // under the new value.
        if let Some(first) = &self.trees {
            if let Some(second) = &first.next {
                if first.size == second.size {
                    let tree = Node::Branch(val, Rc::clone(&first.tree), Rc::clone(&second.tree));
                    return Self::cons(2 * first.size + 1, tree, second.next.clone());
                }
            }
        }
        Self::cons(1, Node::Leaf(val), self.trees.clone())
    }

    fn cons(size: usize, tree: Node<T>, next: Option<Rc<Cons<T>>>) -> Self {
        Self {
            trees: Some(Rc::new(Cons {
                size,
                tree: Rc::new(tree),
                next,
            })),
        }
    }

    /// The trees, front first.
    fn conses(&self) -> impl Iterator<Item = &Cons<T>> {
        std::iter::successors(self.trees.as_deref(), |c| c.next.as_deref())
    }

    /// Look up a de Bruijn index. Returns `None` if out of bounds.
    pub fn get(&self, mut index: usize) -> Option<&T> {
        for cons in self.conses() {
            if index < cons.size {
                return find_tree(&cons.tree, index, cons.size);
            }
            index -= cons.size;
        }
        None
    }

    /// Iterate over all values in order (index 0 first).
    pub fn iter(&self) -> EnvIter<'_, T> {
        let mut pending: Vec<&Node<T>> = self.conses().map(|c| &*c.tree).collect();
        pending.reverse();
        EnvIter { pending }
    }

    /// Check if the environment is empty.
    pub fn is_empty(&self) -> bool {
        self.trees.is_none()
    }

    /// Return the number of bindings.
    pub fn len(&self) -> usize {
        self.conses().map(|c| c.size).sum()
    }
}

/// Find element `index` (in pre-order) of a complete tree of `size` nodes.
/// Iterative; the depth is O(log size) anyway.
fn find_tree<T>(mut node: &Node<T>, mut index: usize, mut size: usize) -> Option<&T> {
    loop {
        match node {
            Node::Leaf(val) => return (index == 0).then_some(val),
            Node::Branch(val, left, right) => {
                if index == 0 {
                    return Some(val);
                }
                size /= 2;
                if index <= size {
                    node = left;
                    index -= 1;
                } else {
                    node = right;
                    index -= size + 1;
                }
            }
        }
    }
}

/// Iterator over environment entries.
#[derive(Debug)]
pub struct EnvIter<'a, T> {
    /// Trees still to visit in pre-order, next on top.
    pending: Vec<&'a Node<T>>,
}

impl<'a, T> Iterator for EnvIter<'a, T> {
    type Item = &'a T;

    fn next(&mut self) -> Option<Self::Item> {
        match self.pending.pop()? {
            Node::Leaf(val) => Some(val),
            Node::Branch(val, left, right) => {
                self.pending.push(right);
                self.pending.push(left);
                Some(val)
            }
        }
    }
}

#[cfg(test)]
mod properties {
    use proptest::prelude::*;

    use super::*;

    proptest! {
        /// `Env` behaves like a stack (a `Vec` read from the top), and pushing
        /// never changes an existing environment.
        #[test]
        fn env_is_a_persistent_stack(values in prop::collection::vec(any::<i32>(), 0..64)) {
            let mut env = Env::empty();
            let mut snapshots = vec![(env.clone(), Vec::new())];
            let mut model: Vec<i32> = Vec::new();
            for v in &values {
                env = env.push(*v);
                model.push(*v);
                snapshots.push((env.clone(), model.clone()));
            }
            for (env, model) in &snapshots {
                prop_assert_eq!(env.len(), model.len());
                prop_assert_eq!(env.is_empty(), model.is_empty());
                for i in 0..=model.len() {
                    let expected = model.len().checked_sub(i + 1).and_then(|j| model.get(j));
                    prop_assert_eq!(env.get(i), expected);
                }
                let top_down: Vec<i32> = model.iter().rev().copied().collect();
                prop_assert_eq!(env.iter().copied().collect::<Vec<_>>(), top_down);
            }
        }
    }
}
