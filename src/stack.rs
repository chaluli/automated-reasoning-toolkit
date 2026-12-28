//! Deep recursion without stack overflow.
//!
//! The syntax layer traverses expressions with explicit stacks, but the
//! game and strategy code recurses on the nesting of games and skeletons,
//! which a formula with many alternating quantifiers makes deep. Each such
//! recursive function runs its body through [`grow`], so recursion depth is
//! bounded by memory rather than by the thread's stack size.

/// Stack that must be left for a call to run on the current segment: more
/// than any recursive step uses between two calls of [`grow`], including
/// the solver calls some steps make.
const RED_ZONE: usize = 1024 * 1024;

/// The size of each new stack segment.
const SEGMENT: usize = 8 * 1024 * 1024;

/// Run `f`, on a new stack segment if the current one has less than
/// [`RED_ZONE`] bytes left.
pub(crate) fn grow<R>(f: impl FnOnce() -> R) -> R {
    stacker::maybe_grow(RED_ZONE, SEGMENT, f)
}
