//! Infrastructure for representing math expressions as trees and graphs
//!
//! There are two families of representations in this module:
//!
//! - A [`Tree`] is a free-floating math expression, which can be cloned
//!   and has overloaded operators for ease of use.  It is **not** deduplicated;
//!   two calls to [`Tree::constant(1.0)`](Tree::constant) will allocate two
//!   different objects.
//!   `Tree` objects are typically used when building up expressions; they
//!   should be converted to `Node` objects (in a particular `Context`) after
//!   they have been constructed.
//! - A [`Context`] is an arena for unique (deduplicated) math expressions,
//!   which are represented as [`Node`] handles.  Each `Node` is specific to a
//!   particular context.  Only `Node` objects can be converted into
//!   [`Function`](crate::eval::Function) objects for evaluation.
//!
//! In other words, the typical workflow is `Tree → (Context, Node) → Function`.
mod op;
mod tree;

pub use op::{BinaryOpcode, Op, UnaryOpcode};
pub use tree::{Tree, TreeOp};

use crate::var::Var;

use std::collections::{BTreeMap, HashMap};
use std::fmt::Write;
use std::io::{BufRead, BufReader, Read};
use std::sync::Arc;

use nalgebra::Matrix4;
use ordered_float::OrderedFloat;

/// Handle to a node within a particular [`Context`]
///
/// The `'id` lifetime is used so that nodes cannot be used with contexts other
/// than the one which created them.
#[derive(Copy, Clone, Debug, Eq, PartialEq, Hash, Ord, PartialOrd)]
pub struct Node<'id> {
    id: usize,
    _brand: Brand<'id>,
}

impl<'id> Node<'id> {
    /// Returns the inner `usize`
    fn get(&self) -> usize {
        self.id
    }
}

/// A `Context` holds a set of deduplicated constants, variables, and
/// operations.
///
/// It should be thought of like an arena allocator: it grows over time, then
/// frees all of its contents when dropped.  There is no reference counting
/// within the context.
///
/// Items in the context are accessed with [`Node`] keys, which are simple
/// handles into an internal map.  Inside the context, operations are
/// represented with the [`Op`] type.
///
/// To do work using a `Context`, use [`Context::with_ctx`], which accepts a
/// closure taking a single `mut Context` argument.  This is necessary to
/// prevent nodes from leaking out of the scope in which they are valid.
///
/// To be more specific, `Node` keys are tied to a specific context by the `'id`
/// lifetime, which is invariant.  It is not possible for nodes to be used
/// across two different contexts, even if they are simultaneously live:
///
/// ```compile_fail
/// # use fidget_core::context::Context;
/// Context::with_ctx(|mut ctx_a| {
///     let x = ctx_a.x();
///     Context::with_ctx(|mut ctx_b| {
///         let y = ctx_b.y();
///         let sum = ctx_b.add(x, y); // fails because x is from ctx_a
///     });
/// });
/// ```
///
/// Similarly, it's not possible for nodes to escape their context scope and be
/// used elsewhere:
/// ```compile_fail
/// # use fidget_core::context::Context;
/// let x = Context::with_ctx(|mut ctx_a| {
///     ctx_a.x()
/// });
/// Context::with_ctx(|mut ctx_b| {
///     let y = ctx_b.y();
///     let sum = ctx_b.add(x, y); // fails because x is from ctx_a
/// });
/// ```
#[derive(Debug)]
pub struct Context<'id> {
    /// Packed list of operations (append-only)
    ops: Vec<Op<'id>>,

    /// Stores the rank of a given operation
    ///
    /// Anything with zero arguments is rank-0; everything else is
    /// `max(child rank) + 1`.
    rank: Vec<usize>,

    /// Map from operation back to index in `ops`
    index: HashMap<Op<'id>, usize>,

    /// Lifetime brand
    _brand: Brand<'id>,
}

/// Phantom data that's invariant in `'id`
type Brand<'id> = std::marker::PhantomData<fn(&'id ()) -> &'id ()>;

impl<'id> Context<'id> {
    /// Do work within a temporary context
    ///
    /// It is expected that the `f` closure will return a value that is _not_
    /// scoped to the context, e.g. a shape or function object
    ///
    /// ```
    /// # use fidget_core::{context::Context, vm::VmFunction, eval::MathFunction};
    /// let out = Context::with_ctx(|mut ctx| {
    ///     let x = ctx.x();
    ///     VmFunction::from_context(&ctx, &[x])
    /// });
    /// // do something with `out` here!
    /// ```
    pub fn with_ctx<R>(f: impl for<'a> FnOnce(Context<'a>) -> R) -> R {
        f(Self {
            ops: vec![],
            rank: vec![],
            index: HashMap::new(),
            _brand: std::marker::PhantomData,
        })
    }

    /// Returns the number of [`Op`] nodes in the context
    ///
    /// ```
    /// # use fidget_core::context::Context;
    /// Context::with_ctx(|mut ctx| {
    ///     let x = ctx.x();
    ///     assert_eq!(ctx.len(), 1);
    ///     let y = ctx.y();
    ///     assert_eq!(ctx.len(), 2);
    /// });
    /// ```
    pub fn len(&self) -> usize {
        self.ops.len()
    }

    /// Checks whether the context is empty
    pub fn is_empty(&self) -> bool {
        self.ops.is_empty()
    }

    fn insert_op(&mut self, op: Op<'id>) -> Node<'id> {
        let id = *self.index.entry(op).or_insert_with(|| {
            let out = self.ops.len();
            let rank = op
                .iter_children()
                .map(|c| self.rank[c.id])
                .max()
                .map(|v| v + 1)
                .unwrap_or(0);
            self.ops.push(op);
            self.rank.push(rank);
            out
        });
        Node {
            id,
            _brand: std::marker::PhantomData,
        }
    }

    /// Looks up the constant associated with the given node.
    ///
    /// If the node is not a constant, returns `None`.
    pub fn get_const(&self, n: Node<'id>) -> Option<f32> {
        match self.get_op(n) {
            Op::Const(c) => Some(c.0),
            _ => None,
        }
    }

    /// Looks up the [`Var`] associated with the given node.
    ///
    /// If the node is not associated with a [`Var`], returns `None`
    pub fn get_var(&self, n: Node<'id>) -> Option<Var> {
        match self.get_op(n) {
            Op::Input(v) => Some(*v),
            _ => None,
        }
    }

    ////////////////////////////////////////////////////////////////////////////
    // Primitives
    /// Constructs or finds a [`Var::X`] node
    /// ```
    /// # use fidget_core::context::Context;
    /// let v = Context::with_ctx(|mut ctx| {
    ///     let x = ctx.x();
    ///     ctx.eval_xyz(x, 1.0, 0.0, 0.0).unwrap()
    /// });
    /// assert_eq!(v, 1.0);
    /// ```
    pub fn x(&mut self) -> Node<'id> {
        self.var(Var::X)
    }

    /// Constructs or finds a [`Var::Y`] node
    pub fn y(&mut self) -> Node<'id> {
        self.var(Var::Y)
    }

    /// Constructs or finds a [`Var::Z`] node
    pub fn z(&mut self) -> Node<'id> {
        self.var(Var::Z)
    }

    /// Constructs or finds a variable input node
    ///
    /// To make an anonymous variable, call this function with [`Var::new()`]:
    ///
    /// ```
    /// # use fidget_core::{context::Context, var::Var};
    /// # use std::collections::HashMap;
    /// Context::with_ctx(|mut ctx| {
    ///     let v1 = ctx.var(Var::new());
    ///     let v2 = ctx.var(Var::new());
    ///     assert_ne!(v1, v2);
    ///
    ///     let mut vars = HashMap::new();
    ///     vars.insert(ctx.get_var(v1).unwrap(), 3.0);
    ///     assert_eq!(ctx.eval(v1, &vars).unwrap(), 3.0);
    ///     assert!(ctx.eval(v2, &vars).is_err()); // v2 isn't in the map
    /// });
    /// ```
    pub fn var(&mut self, v: Var) -> Node<'id> {
        self.insert_op(Op::Input(v))
    }

    /// Returns a 3-element array of `X`, `Y`, `Z` nodes
    pub fn axes(&mut self) -> [Node<'id>; 3] {
        [self.x(), self.y(), self.z()]
    }

    /// Returns a node representing the given constant value.
    /// ```
    /// # use fidget_core::context::Context;
    /// let v = Context::with_ctx(|mut ctx| {
    ///     let a = ctx.constant(3.0);
    ///     ctx.eval_xyz(a, 0.0, 0.0, 0.0).unwrap()
    /// });
    /// assert_eq!(v, 3.0);
    /// ```
    pub fn constant(&mut self, f: f32) -> Node<'id> {
        self.insert_op(Op::Const(OrderedFloat(f)))
    }

    ////////////////////////////////////////////////////////////////////////////
    // Helper functions to create nodes with constant folding
    /// Find or create a [Node] for the given unary operation, with constant
    /// folding.
    fn op_unary(&mut self, a: Node<'id>, op: UnaryOpcode) -> Node<'id> {
        let op_a = *self.get_op(a);
        if let Op::Const(a) = op_a {
            self.constant(op.eval(a.0))
        } else {
            self.insert_op(Op::Unary(op, a))
        }
    }

    /// Find or create a [Node] for the given binary operation, with constant
    /// folding.
    fn op_binary(
        &mut self,
        a: Node<'id>,
        b: Node<'id>,
        op: BinaryOpcode,
    ) -> Node<'id> {
        let op_a = *self.get_op(a);
        let op_b = *self.get_op(b);
        if let (Op::Const(a), Op::Const(b)) = (op_a, op_b) {
            self.constant(op.eval(a.0, b.0))
        } else {
            self.insert_op(Op::Binary(op, a, b))
        }
    }

    /// Find or create a [Node] for the given commutative operation, with
    /// constant folding; deduplication is encouraged by sorting `a` and `b`.
    fn op_binary_commutative(
        &mut self,
        a: Node<'id>,
        b: Node<'id>,
        op: BinaryOpcode,
    ) -> Node<'id> {
        self.op_binary(a.min(b), a.max(b), op)
    }

    /// Find or create a [Node] for the given commutative operation, with
    /// constant folding and left-biased trees.  "Left-biased trees" means that
    /// the `lhs` of the operation will be the tree with greater rank.
    ///
    /// Why do we care about tree bias?  When simplifying an instruction tape,
    /// if a `min/max` node unambiguously chooses the LHS/RHS branch which
    /// shares a register with the output, we can remove the node entirely
    /// (instead of needing to inject a "copy register" operation).  This
    /// doesn't matter for our CPU evaluators, which always redo register
    /// allocation, but _does_ matter for bytecode evaluators (right now, only
    /// the GPU evaluator).
    ///
    /// To take advantage of this simplification, we want to increase the odds
    /// that the chosen branch shares a register with the output.  A branch with
    /// higher rank is more likely to be chosen, because it's probably
    /// accumulating more operations.  Finally, our register allocator prefers
    /// to reuse the output register as the `lhs` argument, i.e. operations of
    /// the form `$1 = min($1, $2)`.
    ///
    /// Putting it all together:
    /// - We want the output to share a register with the most-likely input
    /// - The most-likely input is probably the one with highest rank
    /// - The output is probably going to share a register with the `lhs`
    /// - Therefore, we should make sure that the `lhs` has highest rank
    fn op_binary_commutative_biased(
        &mut self,
        a: Node<'id>,
        b: Node<'id>,
        op: BinaryOpcode,
    ) -> Node<'id> {
        // If ranks are the same, we fall back to sorting by node id
        let ra = (std::cmp::Reverse(self.rank[a.id]), a);
        let rb = (std::cmp::Reverse(self.rank[b.id]), b);
        let lhs = ra.min(rb);
        let rhs = ra.max(rb);
        self.op_binary(lhs.1, rhs.1, op)
    }

    /// Builds an addition node
    /// ```
    /// # use fidget_core::context::Context;
    /// let v = Context::with_ctx(|mut ctx| {
    ///     let x = ctx.x();
    ///     let op = ctx.add(x, 1.0);
    ///     ctx.eval_xyz(op, 1.0, 0.0, 0.0).unwrap()
    /// });
    /// assert_eq!(v, 2.0);
    /// ```
    pub fn add<A: IntoNode<'id>, B: IntoNode<'id>>(
        &mut self,
        a: A,
        b: B,
    ) -> Node<'id> {
        let a: Node = a.into_node(self);
        let b: Node = b.into_node(self);
        if a == b {
            let two = self.constant(2.0);
            self.mul(a, two)
        } else {
            match (self.get_const(a), self.get_const(b)) {
                (Some(0.0), _) => b,
                (_, Some(0.0)) => a,
                _ => self.op_binary_commutative(a, b, BinaryOpcode::Add),
            }
        }
    }

    /// Builds an multiplication node
    /// ```
    /// # use fidget_core::context::Context;
    /// let v = Context::with_ctx(|mut ctx| {
    ///     let x = ctx.x();
    ///     let op = ctx.mul(x, 5.0);
    ///     ctx.eval_xyz(op, 2.0, 0.0, 0.0).unwrap()
    /// });
    /// assert_eq!(v, 10.0);
    /// ```
    pub fn mul<A: IntoNode<'id>, B: IntoNode<'id>>(
        &mut self,
        a: A,
        b: B,
    ) -> Node<'id> {
        let a = a.into_node(self);
        let b = b.into_node(self);
        if a == b {
            self.square(a)
        } else {
            match (self.get_const(a), self.get_const(b)) {
                (Some(1.0), _) => b,
                (_, Some(1.0)) => a,
                (Some(0.0), _) => a,
                (_, Some(0.0)) => b,
                _ => self.op_binary_commutative(a, b, BinaryOpcode::Mul),
            }
        }
    }

    /// Builds an `min` node
    /// ```
    /// # use fidget_core::context::Context;
    /// let v = Context::with_ctx(|mut ctx| {
    ///     let x = ctx.x();
    ///     let op = ctx.min(x, 5.0);
    ///     ctx.eval_xyz(op, 2.0, 0.0, 0.0).unwrap()
    /// });
    /// assert_eq!(v, 2.0);
    /// ```
    pub fn min<A: IntoNode<'id>, B: IntoNode<'id>>(
        &mut self,
        a: A,
        b: B,
    ) -> Node<'id> {
        let a = a.into_node(self);
        let b = b.into_node(self);
        if a == b {
            a
        } else {
            self.op_binary_commutative_biased(a, b, BinaryOpcode::Min)
        }
    }
    /// Builds an `max` node
    /// ```
    /// # use fidget_core::context::Context;
    /// let v = Context::with_ctx(|mut ctx| {
    ///     let x = ctx.x();
    ///     let op = ctx.max(x, 5.0);
    ///     ctx.eval_xyz(op, 2.0, 0.0, 0.0).unwrap()
    /// });
    /// assert_eq!(v, 5.0);
    /// ```
    pub fn max<A: IntoNode<'id>, B: IntoNode<'id>>(
        &mut self,
        a: A,
        b: B,
    ) -> Node<'id> {
        let a = a.into_node(self);
        let b = b.into_node(self);
        if a == b {
            a
        } else {
            self.op_binary_commutative_biased(a, b, BinaryOpcode::Max)
        }
    }

    /// Builds an `and` node
    ///
    /// If both arguments are non-zero, returns the right-hand argument.
    /// Otherwise, returns zero.
    ///
    /// This node can be simplified using a tracing evaluator:
    /// - If the left-hand argument is zero, simplify to just that argument
    /// - If the left-hand argument is non-zero, simplify to the other argument
    /// ```
    /// # use fidget_core::context::Context;
    /// Context::with_ctx(|mut ctx| {
    ///     let x = ctx.x();
    ///     let y = ctx.y();
    ///     let op = ctx.and(x, y);
    ///     let v = ctx.eval_xyz(op, 1.0, 0.0, 0.0).unwrap();
    ///     assert_eq!(v, 0.0);
    ///     let v = ctx.eval_xyz(op, 1.0, 1.0, 0.0).unwrap();
    ///     assert_eq!(v, 1.0);
    ///     let v = ctx.eval_xyz(op, 1.0, 2.0, 0.0).unwrap();
    ///     assert_eq!(v, 2.0);
    /// });
    /// ```
    pub fn and<A: IntoNode<'id>, B: IntoNode<'id>>(
        &mut self,
        a: A,
        b: B,
    ) -> Node<'id> {
        let a = a.into_node(self);
        let b = b.into_node(self);

        let op_a = *self.get_op(a);
        if let Op::Const(v) = op_a {
            if v.0 == 0.0 { a } else { b }
        } else {
            self.op_binary(a, b, BinaryOpcode::And)
        }
    }

    /// Builds an `or` node
    ///
    /// If the left-hand argument is non-zero, it is returned.  Otherwise, the
    /// right-hand argument is returned.
    ///
    /// This node can be simplified using a tracing evaluator.
    /// ```
    /// # use fidget_core::context::Context;
    /// Context::with_ctx(|mut ctx| {
    ///     let x = ctx.x();
    ///     let y = ctx.y();
    ///     let op = ctx.or(x, y);
    ///     let v = ctx.eval_xyz(op, 1.0, 0.0, 0.0).unwrap();
    ///     assert_eq!(v, 1.0);
    ///     let v = ctx.eval_xyz(op, 0.0, 0.0, 0.0).unwrap();
    ///     assert_eq!(v, 0.0);
    ///     let v = ctx.eval_xyz(op, 0.0, 3.0, 0.0).unwrap();
    ///     assert_eq!(v, 3.0);
    /// });
    /// ```
    pub fn or<A: IntoNode<'id>, B: IntoNode<'id>>(
        &mut self,
        a: A,
        b: B,
    ) -> Node<'id> {
        let a = a.into_node(self);
        let b = b.into_node(self);

        let op_a = *self.get_op(a);
        let op_b = *self.get_op(b);
        if let Op::Const(v) = op_a {
            if v.0 != 0.0 {
                return a;
            } else {
                return b;
            }
        } else if let Op::Const(v) = op_b
            && v.0 == 0.0
        {
            return a;
        }
        self.op_binary(a, b, BinaryOpcode::Or)
    }

    /// Builds a logical negation node
    ///
    /// The output is 1 if the argument is 0, and 0 otherwise.
    pub fn not<A: IntoNode<'id>>(&mut self, a: A) -> Node<'id> {
        let a = a.into_node(self);
        self.op_unary(a, UnaryOpcode::Not)
    }

    /// Builds a unary negation node
    /// ```
    /// # use fidget_core::context::Context;
    /// let v = Context::with_ctx(|mut ctx| {
    ///     let x = ctx.x();
    ///     let op = ctx.neg(x);
    ///     ctx.eval_xyz(op, 2.0, 0.0, 0.0).unwrap()
    /// });
    /// assert_eq!(v, -2.0);
    /// ```
    pub fn neg<A: IntoNode<'id>>(&mut self, a: A) -> Node<'id> {
        let a = a.into_node(self);
        self.op_unary(a, UnaryOpcode::Neg)
    }

    /// Builds a reciprocal node
    /// ```
    /// # use fidget_core::context::Context;
    /// let v = Context::with_ctx(|mut ctx| {
    ///     let x = ctx.x();
    ///     let op = ctx.recip(x);
    ///     ctx.eval_xyz(op, 2.0, 0.0, 0.0).unwrap()
    /// });
    /// assert_eq!(v, 0.5);
    /// ```
    pub fn recip<A: IntoNode<'id>>(&mut self, a: A) -> Node<'id> {
        let a = a.into_node(self);
        self.op_unary(a, UnaryOpcode::Recip)
    }

    /// Builds a node which calculates the absolute value of its input
    /// ```
    /// # use fidget_core::context::Context;
    /// Context::with_ctx(|mut ctx| {
    ///     let x = ctx.x();
    ///     let op = ctx.abs(x);
    ///     let v = ctx.eval_xyz(op, 2.0, 0.0, 0.0).unwrap();
    ///     assert_eq!(v, 2.0);
    ///     let v = ctx.eval_xyz(op, -2.0, 0.0, 0.0).unwrap();
    ///     assert_eq!(v, 2.0);
    /// });
    /// ```
    pub fn abs<A: IntoNode<'id>>(&mut self, a: A) -> Node<'id> {
        let a = a.into_node(self);
        self.op_unary(a, UnaryOpcode::Abs)
    }

    /// Builds a node which calculates the square root of its input
    /// ```
    /// # use fidget_core::context::Context;
    /// let v = Context::with_ctx(|mut ctx| {
    ///     let x = ctx.x();
    ///     let op = ctx.sqrt(x);
    ///     ctx.eval_xyz(op, 4.0, 0.0, 0.0).unwrap()
    /// });
    /// assert_eq!(v, 2.0);
    /// ```
    pub fn sqrt<A: IntoNode<'id>>(&mut self, a: A) -> Node<'id> {
        let a = a.into_node(self);
        self.op_unary(a, UnaryOpcode::Sqrt)
    }

    /// Builds a node which calculates the sine of its input (in radians)
    /// ```
    /// # use fidget_core::context::Context;
    /// let v = Context::with_ctx(|mut ctx| {
    ///     let x = ctx.x();
    ///     let op = ctx.sin(x);
    ///     ctx.eval_xyz(op, std::f32::consts::PI / 2.0, 0.0, 0.0).unwrap()
    /// });
    /// assert_eq!(v, 1.0);
    /// ```
    pub fn sin<A: IntoNode<'id>>(&mut self, a: A) -> Node<'id> {
        let a = a.into_node(self);
        self.op_unary(a, UnaryOpcode::Sin)
    }

    /// Builds a node which calculates the cosine of its input (in radians)
    pub fn cos<A: IntoNode<'id>>(&mut self, a: A) -> Node<'id> {
        let a = a.into_node(self);
        self.op_unary(a, UnaryOpcode::Cos)
    }

    /// Builds a node which calculates the tangent of its input (in radians)
    pub fn tan<A: IntoNode<'id>>(&mut self, a: A) -> Node<'id> {
        let a = a.into_node(self);
        self.op_unary(a, UnaryOpcode::Tan)
    }

    /// Builds a node which calculates the arcsine of its input (in radians)
    pub fn asin<A: IntoNode<'id>>(&mut self, a: A) -> Node<'id> {
        let a = a.into_node(self);
        self.op_unary(a, UnaryOpcode::Asin)
    }

    /// Builds a node which calculates the arccosine of its input (in radians)
    pub fn acos<A: IntoNode<'id>>(&mut self, a: A) -> Node<'id> {
        let a = a.into_node(self);
        self.op_unary(a, UnaryOpcode::Acos)
    }

    /// Builds a node which calculates the arctangent of its input (in radians)
    pub fn atan<A: IntoNode<'id>>(&mut self, a: A) -> Node<'id> {
        let a = a.into_node(self);
        self.op_unary(a, UnaryOpcode::Atan)
    }

    /// Builds a node which calculates the exponent of its input
    pub fn exp<A: IntoNode<'id>>(&mut self, a: A) -> Node<'id> {
        let a = a.into_node(self);
        self.op_unary(a, UnaryOpcode::Exp)
    }

    /// Builds a node which calculates the natural log of its input
    pub fn ln<A: IntoNode<'id>>(&mut self, a: A) -> Node<'id> {
        let a = a.into_node(self);
        self.op_unary(a, UnaryOpcode::Ln)
    }

    ////////////////////////////////////////////////////////////////////////////
    // Derived functions
    /// Builds a node which squares its input
    /// ```
    /// # use fidget_core::context::Context;
    /// let v = Context::with_ctx(|mut ctx| {
    ///     let x = ctx.x();
    ///     let op = ctx.square(x);
    ///     ctx.eval_xyz(op, 2.0, 0.0, 0.0).unwrap()
    /// });
    /// assert_eq!(v, 4.0);
    /// ```
    pub fn square<A: IntoNode<'id>>(&mut self, a: A) -> Node<'id> {
        let a = a.into_node(self);
        self.op_unary(a, UnaryOpcode::Square)
    }

    /// Builds a node which takes the floor of its input
    /// ```
    /// # use fidget_core::context::Context;
    /// let v = Context::with_ctx(|mut ctx| {
    ///     let x = ctx.x();
    ///     let op = ctx.floor(x);
    ///     ctx.eval_xyz(op, 1.2, 0.0, 0.0).unwrap()
    /// });
    /// assert_eq!(v, 1.0);
    /// ```
    pub fn floor<A: IntoNode<'id>>(&mut self, a: A) -> Node<'id> {
        let a = a.into_node(self);
        self.op_unary(a, UnaryOpcode::Floor)
    }

    /// Builds a node which takes the ceiling of its input
    /// ```
    /// # use fidget_core::context::Context;
    /// let v = Context::with_ctx(|mut ctx| {
    ///     let x = ctx.x();
    ///     let op = ctx.ceil(x);
    ///     ctx.eval_xyz(op, 1.2, 0.0, 0.0).unwrap()
    /// });
    /// assert_eq!(v, 2.0);
    /// ```
    pub fn ceil<A: IntoNode<'id>>(&mut self, a: A) -> Node<'id> {
        let a = a.into_node(self);
        self.op_unary(a, UnaryOpcode::Ceil)
    }

    /// Builds a node which rounds its input to the nearest integer
    /// ```
    /// # use fidget_core::context::Context;
    /// Context::with_ctx(|mut ctx| {
    ///     let x = ctx.x();
    ///     let op = ctx.round(x);
    ///     let v = ctx.eval_xyz(op, 1.2, 0.0, 0.0).unwrap();
    ///     assert_eq!(v, 1.0);
    ///     let v = ctx.eval_xyz(op, 1.6, 0.0, 0.0).unwrap();
    ///     assert_eq!(v, 2.0);
    ///     let v = ctx.eval_xyz(op, 1.5, 0.0, 0.0).unwrap();
    ///     assert_eq!(v, 2.0); // rounds away from 0.0 if ambiguous
    /// });
    /// ```
    pub fn round<A: IntoNode<'id>>(&mut self, a: A) -> Node<'id> {
        let a = a.into_node(self);
        self.op_unary(a, UnaryOpcode::Round)
    }

    /// Builds a node which performs subtraction.
    /// ```
    /// # use fidget_core::context::Context;
    /// let v = Context::with_ctx(|mut ctx| {
    ///     let x = ctx.x();
    ///     let y = ctx.y();
    ///     let op = ctx.sub(x, y);
    ///     ctx.eval_xyz(op, 3.0, 2.0, 0.0).unwrap()
    /// });
    /// assert_eq!(v, 1.0);
    /// ```
    pub fn sub<A: IntoNode<'id>, B: IntoNode<'id>>(
        &mut self,
        a: A,
        b: B,
    ) -> Node<'id> {
        let a = a.into_node(self);
        let b = b.into_node(self);

        match (self.get_const(a), self.get_const(b)) {
            (Some(0.0), _) => self.neg(b),
            (_, Some(0.0)) => a,
            _ => self.op_binary(a, b, BinaryOpcode::Sub),
        }
    }

    /// Builds a node which performs division.
    /// ```
    /// # use fidget_core::context::Context;
    /// let v = Context::with_ctx(|mut ctx| {
    ///     let x = ctx.x();
    ///     let y = ctx.y();
    ///     let op = ctx.div(x, y);
    ///     ctx.eval_xyz(op, 3.0, 2.0, 0.0).unwrap()
    /// });
    /// assert_eq!(v, 1.5);
    /// ```
    pub fn div<A: IntoNode<'id>, B: IntoNode<'id>>(
        &mut self,
        a: A,
        b: B,
    ) -> Node<'id> {
        let a = a.into_node(self);
        let b = b.into_node(self);

        match (self.get_const(a), self.get_const(b)) {
            (Some(0.0), _) => a,
            (_, Some(1.0)) => a,
            _ => self.op_binary(a, b, BinaryOpcode::Div),
        }
    }

    /// Builds a node which computes `atan2(y, x)`
    /// ```
    /// # use fidget_core::context::Context;
    /// let v = Context::with_ctx(|mut ctx| {
    ///     let x = ctx.x();
    ///     let y = ctx.y();
    ///     let op = ctx.atan2(y, x);
    ///     ctx.eval_xyz(op, 0.0, 1.0, 0.0).unwrap()
    /// });
    /// assert_eq!(v, std::f32::consts::FRAC_PI_2);
    /// ```
    pub fn atan2<A: IntoNode<'id>, B: IntoNode<'id>>(
        &mut self,
        y: A,
        x: B,
    ) -> Node<'id> {
        let y = y.into_node(self);
        let x = x.into_node(self);

        self.op_binary(y, x, BinaryOpcode::Atan)
    }

    /// Builds a node that compares two values
    ///
    /// The result is -1 if `a < b`, +1 if `a > b`, 0 if `a == b`, and `NaN` if
    /// either side is `NaN`.
    /// ```
    /// # use fidget_core::context::Context;
    /// Context::with_ctx(|mut ctx| {
    ///     let x = ctx.x();
    ///     let op = ctx.compare(x, 1.0);
    ///     let v = ctx.eval_xyz(op, 0.0, 0.0, 0.0).unwrap();
    ///     assert_eq!(v, -1.0);
    ///     let v = ctx.eval_xyz(op, 2.0, 0.0, 0.0).unwrap();
    ///     assert_eq!(v, 1.0);
    ///     let v = ctx.eval_xyz(op, 1.0, 0.0, 0.0).unwrap();
    ///     assert_eq!(v, 0.0);
    /// });
    /// ```
    pub fn compare<A: IntoNode<'id>, B: IntoNode<'id>>(
        &mut self,
        a: A,
        b: B,
    ) -> Node<'id> {
        let a = a.into_node(self);
        let b = b.into_node(self);
        self.op_binary(a, b, BinaryOpcode::Compare)
    }

    /// Builds a node which performs pseudo-random mixing of two values
    pub fn mix<A: IntoNode<'id>, B: IntoNode<'id>>(
        &mut self,
        a: A,
        b: B,
    ) -> Node<'id> {
        let a = a.into_node(self);
        let b = b.into_node(self);
        self.op_binary(a, b, BinaryOpcode::Mix)
    }

    /// Builds a node that returns a pseudo-random value
    pub fn rand<A: IntoNode<'id>>(&mut self, a: A) -> Node<'id> {
        let a = a.into_node(self);
        self.op_unary(a, UnaryOpcode::Rand)
    }

    /// Builds a expression that is 1 if `lhs < rhs` and 0 otherwise
    ///
    /// ```
    /// # use fidget_core::context::Context;
    /// Context::with_ctx(|mut ctx| {
    ///     let x = ctx.x();
    ///     let y = ctx.y();
    ///     let op = ctx.less_than(x, y);
    ///     let v = ctx.eval_xyz(op, 0.0, 1.0, 0.0).unwrap();
    ///     assert_eq!(v, 1.0);
    ///     let v = ctx.eval_xyz(op, 1.0, 1.0, 0.0).unwrap();
    ///     assert_eq!(v, 0.0);
    ///     let v = ctx.eval_xyz(op, 2.0, 1.0, 0.0).unwrap();
    ///     assert_eq!(v, 0.0);
    /// });
    /// ```
    pub fn less_than<A: IntoNode<'id>, B: IntoNode<'id>>(
        &mut self,
        lhs: A,
        rhs: B,
    ) -> Node<'id> {
        let lhs = lhs.into_node(self);
        let rhs = rhs.into_node(self);
        let cmp = self.op_binary(rhs, lhs, BinaryOpcode::Compare);
        self.max(cmp, 0.0)
    }

    /// Builds a node that is 1 if `lhs <= rhs` and 0 otherwise
    ///
    /// ```
    /// # use fidget_core::context::Context;
    /// Context::with_ctx(|mut ctx| {
    ///     let x = ctx.x();
    ///     let y = ctx.y();
    ///     let op = ctx.less_than_or_equal(x, y);
    ///     let v = ctx.eval_xyz(op, 0.0, 1.0, 0.0).unwrap();
    ///     assert_eq!(v, 1.0);
    ///     let v = ctx.eval_xyz(op, 1.0, 1.0, 0.0).unwrap();
    ///     assert_eq!(v, 1.0);
    ///     let v = ctx.eval_xyz(op, 2.0, 1.0, 0.0).unwrap();
    ///     assert_eq!(v, 0.0);
    /// });
    /// ```
    pub fn less_than_or_equal<A: IntoNode<'id>, B: IntoNode<'id>>(
        &mut self,
        lhs: A,
        rhs: B,
    ) -> Node<'id> {
        let lhs = lhs.into_node(self);
        let rhs = rhs.into_node(self);
        let cmp = self.op_binary(rhs, lhs, BinaryOpcode::Compare);
        let shift = self.add(cmp, 1.0);
        self.min(shift, 1.0)
    }

    /// Builds a node that takes the modulo (least non-negative remainder)
    pub fn modulo<A: IntoNode<'id>, B: IntoNode<'id>>(
        &mut self,
        a: A,
        b: B,
    ) -> Node<'id> {
        let a = a.into_node(self);
        let b = b.into_node(self);
        self.op_binary(a, b, BinaryOpcode::Mod)
    }

    /// Builds a node that returns the first node if the condition is not
    /// equal to zero, else returns the other node
    ///
    /// In other words, the result is `a` if `condition != 0`, otherwise the
    /// result is `b`.
    /// ```
    /// # use fidget_core::context::Context;
    /// Context::with_ctx(|mut ctx| {
    ///     let x = ctx.x();
    ///     let y = ctx.y();
    ///     let z = ctx.z();
    ///
    ///     let if_else = ctx.if_nonzero_else(x, y, z);
    ///
    ///     assert_eq!(ctx.eval_xyz(if_else, 0.0, 2.0, 3.0).unwrap(), 3.0);
    ///     assert_eq!(ctx.eval_xyz(if_else, 1.0, 2.0, 3.0).unwrap(), 2.0);
    ///     assert_eq!(ctx.eval_xyz(if_else, 0.0, f32::NAN, 3.0).unwrap(), 3.0);
    ///     assert_eq!(ctx.eval_xyz(if_else, 1.0, 2.0, f32::NAN).unwrap(), 2.0);
    /// });
    /// ```
    pub fn if_nonzero_else<
        Condition: IntoNode<'id>,
        A: IntoNode<'id>,
        B: IntoNode<'id>,
    >(
        &mut self,
        condition: Condition,
        a: A,
        b: B,
    ) -> Node<'id> {
        let condition = condition.into_node(self);
        let a = a.into_node(self);
        let b = b.into_node(self);

        let lhs = self.and(condition, a);
        let n_condition = self.not(condition);
        let rhs = self.and(n_condition, b);
        self.or(lhs, rhs)
    }

    ////////////////////////////////////////////////////////////////////////////
    /// Evaluates the given node with the provided values for X, Y, and Z.
    ///
    /// This is inefficient because it constructs a
    /// [`VmFunction`](crate::vm::VmFunction) under the hood (and then discards
    /// it); if you will be doing many evaluations, consider building a
    /// [`Shape`](crate::shape::Shape) of some kind and using its evaluators
    /// instead.
    ///
    /// ```
    /// # use fidget_core::context::Context;
    /// let v = Context::with_ctx(|mut ctx| {
    ///     let x = ctx.x();
    ///     let y = ctx.y();
    ///     let z = ctx.z();
    ///     let op = ctx.mul(x, y);
    ///     let op = ctx.div(op, z);
    ///     ctx.eval_xyz(op, 3.0, 5.0, 2.0).unwrap()
    /// });
    /// assert_eq!(v, 7.5); // (3.0 * 5.0) / 2.0
    /// ```
    pub fn eval_xyz(
        &self,
        root: Node<'id>,
        x: f32,
        y: f32,
        z: f32,
    ) -> Result<f32, EvalError> {
        let vars = [(Var::X, x), (Var::Y, y), (Var::Z, z)]
            .into_iter()
            .collect();
        self.eval(root, &vars)
    }

    /// Evaluates the given node with a generic set of variables
    ///
    /// This is inefficient because it constructs a
    /// [`VmFunction`](crate::vm::VmFunction) under the hood (and then discards
    /// it); if you will be doing many evaluations, consider building a
    /// [`Function`](crate::eval::Function) of some kind and using its
    /// evaluators instead.
    pub fn eval(
        &self,
        root: Node<'id>,
        vars: &HashMap<Var, f32>,
    ) -> Result<f32, EvalError> {
        use crate::{
            eval::{
                Function, MathFunction, TracingEvalError, TracingEvaluator,
            },
            var::TracingArgError,
        };

        let shape = crate::vm::VmFunction::from_context(self, &[root]);
        let tape = shape.point_tape(Default::default());
        let mut evaluator = crate::vm::VmPointEval::default();
        let shape_vars = shape.vars();
        let mut var_slice = vec![0.0; shape_vars.len()];
        for (v, i) in shape_vars.iter() {
            let Some(value) = vars.get(&v) else {
                return Err(EvalError::MissingVar(v));
            };
            var_slice[i] = *value;
        }
        let out = match evaluator.eval(&tape, &var_slice) {
            Ok((out, _)) => out,
            // We know that we've provided a correctly-sized slice
            Err(TracingEvalError(TracingArgError::BadVarSlice(..))) => {
                unreachable!()
            }
        };
        assert_eq!(out.len(), 1);
        Ok(out[0])
    }

    /// Parses a flat text representation of a math tree. For example, the
    /// circle `(- (+ (square x) (square y)) 1)` can be parsed from
    /// ```
    /// # use fidget_core::context::Context;
    /// let txt = "
    /// ## This is a comment!
    /// 0x600000b90000 var-x
    /// 0x600000b900a0 square 0x600000b90000
    /// 0x600000b90050 var-y
    /// 0x600000b900f0 square 0x600000b90050
    /// 0x600000b90140 add 0x600000b900a0 0x600000b900f0
    /// 0x600000b90190 sqrt 0x600000b90140
    /// 0x600000b901e0 const 1
    /// ";
    ///
    ///  Context::with_ctx(|mut ctx| {
    ///     let node = ctx.from_text(&mut txt.as_bytes()).unwrap();
    ///     assert_eq!(ctx.len(), 7);
    ///     // do something with `node` here
    /// });
    /// ```
    ///
    /// This representation is loosely defined and only intended for use in
    /// quick experiments.
    pub fn from_text<R: Read>(
        &mut self,
        r: R,
    ) -> Result<Node<'id>, ParseError> {
        let reader = BufReader::new(r);
        let mut seen = BTreeMap::new();
        let mut last = None;

        for line in reader.lines().map(|line| line.unwrap()) {
            if line.is_empty() || line.starts_with('#') {
                continue;
            }
            let mut iter = line.split_whitespace();
            let i: String = iter.next().unwrap().to_owned();
            let opcode = iter.next().unwrap();

            let mut pop = || {
                let txt = iter.next().unwrap();
                seen.get(txt)
                    .cloned()
                    .ok_or_else(|| ParseError::UnknownVariable(txt.to_string()))
            };
            let node = match opcode {
                "const" => self.constant(iter.next().unwrap().parse().unwrap()),
                "var-x" => self.x(),
                "var-y" => self.y(),
                "var-z" => self.z(),
                "abs" => self.abs(pop()?),
                "neg" => self.neg(pop()?),
                "sqrt" => self.sqrt(pop()?),
                "square" => self.square(pop()?),
                "floor" => self.floor(pop()?),
                "ceil" => self.ceil(pop()?),
                "round" => self.round(pop()?),
                "sin" => self.sin(pop()?),
                "cos" => self.cos(pop()?),
                "tan" => self.tan(pop()?),
                "asin" => self.asin(pop()?),
                "acos" => self.acos(pop()?),
                "atan" => self.atan(pop()?),
                "ln" => self.ln(pop()?),
                "not" => self.not(pop()?),
                "rand" => self.rand(pop()?),
                "exp" => self.exp(pop()?),
                "add" => self.add(pop()?, pop()?),
                "mul" => self.mul(pop()?, pop()?),
                "min" => self.min(pop()?, pop()?),
                "max" => self.max(pop()?, pop()?),
                "div" => self.div(pop()?, pop()?),
                "atan2" => self.atan2(pop()?, pop()?),
                "sub" => self.sub(pop()?, pop()?),
                "compare" => self.compare(pop()?, pop()?),
                "mod" => self.modulo(pop()?, pop()?),
                "and" => self.and(pop()?, pop()?),
                "or" => self.or(pop()?, pop()?),
                "mix" => self.mix(pop()?, pop()?),
                op => return Err(ParseError::UnknownOpcode(op.to_owned())),
            };
            seen.insert(i, node);
            last = Some(node);
        }
        match last {
            Some(node) => Ok(node),
            None => Err(ParseError::EmptyFile),
        }
    }

    /// Converts the entire context into a GraphViz drawing
    pub fn dot(&self) -> String {
        let mut out = "digraph mygraph{\n".to_owned();
        for id in 0..self.ops.len() {
            let node = Node {
                id,
                _brand: std::marker::PhantomData,
            };
            let op = self.get_op(node);
            out += &self.dot_node(node);
            out += &op.dot_edges(node);
        }
        out += "}\n";
        out
    }

    /// Converts the given node into a GraphViz node
    ///
    /// (this is a local function instead of a function on `Op` because it
    ///  requires looking up variables by name)
    fn dot_node(&self, i: Node<'id>) -> String {
        let mut out = format!(r#"n{} [label = ""#, i.get());
        let op = self.get_op(i);
        match op {
            Op::Const(c) => write!(out, "{c}").unwrap(),
            Op::Input(v) => {
                out += &v.to_string();
            }
            Op::Binary(op, ..) => match op {
                BinaryOpcode::Add => out += "add",
                BinaryOpcode::Sub => out += "sub",
                BinaryOpcode::Mul => out += "mul",
                BinaryOpcode::Div => out += "div",
                BinaryOpcode::Atan => out += "atan2",
                BinaryOpcode::Min => out += "min",
                BinaryOpcode::Max => out += "max",
                BinaryOpcode::Compare => out += "compare",
                BinaryOpcode::Mod => out += "mod",
                BinaryOpcode::And => out += "and",
                BinaryOpcode::Or => out += "or",
                BinaryOpcode::Mix => out += "mix",
            },
            Op::Unary(op, ..) => match op {
                UnaryOpcode::Neg => out += "neg",
                UnaryOpcode::Abs => out += "abs",
                UnaryOpcode::Recip => out += "recip",
                UnaryOpcode::Sqrt => out += "sqrt",
                UnaryOpcode::Square => out += "square",
                UnaryOpcode::Floor => out += "floor",
                UnaryOpcode::Ceil => out += "ceil",
                UnaryOpcode::Round => out += "round",
                UnaryOpcode::Sin => out += "sin",
                UnaryOpcode::Cos => out += "cos",
                UnaryOpcode::Tan => out += "tan",
                UnaryOpcode::Asin => out += "asin",
                UnaryOpcode::Acos => out += "acos",
                UnaryOpcode::Atan => out += "atan",
                UnaryOpcode::Exp => out += "exp",
                UnaryOpcode::Ln => out += "ln",
                UnaryOpcode::Not => out += "not",
                UnaryOpcode::Rand => out += "rand",
            },
        };
        write!(
            out,
            r#"" color="{0}1" shape="{1}" fontcolor="{0}4"]"#,
            op.dot_node_color(),
            op.dot_node_shape()
        )
        .unwrap();
        out
    }

    /// Looks up an operation by `Node` handle
    pub fn get_op(&self, node: Node<'id>) -> &Op<'id> {
        // Infallible due to 'id brand
        self.ops
            .get(node.id)
            .expect("node is invalid for this context")
    }

    /// Looks up the rank of a node
    ///
    /// Any node with no children has rank 0; other nodes have a rank of
    /// `max(child rank) + 1`
    ///
    /// ```
    /// # use fidget_core::context::Context;
    /// Context::with_ctx(|mut ctx| {
    ///     let x = ctx.x();
    ///     assert_eq!(ctx.get_rank(x), 0);
    ///     let a = ctx.add(x, 1.0);
    ///     assert_eq!(ctx.get_rank(a), 1);
    /// });
    /// ```
    pub fn get_rank(&self, node: Node<'id>) -> usize {
        self.rank
            .get(node.id)
            .cloned()
            .expect("node is invalid for this context")
    }

    /// Imports the given tree, deduplicating and returning the root
    pub fn import(&mut self, tree: &Tree) -> Node<'id> {
        // A naive remapping implementation would use recursion.  A naive
        // remapping implementation would blow up the stack given any
        // significant tree size.
        //
        // Instead, we maintain our own pseudo-stack here in a pair of Vecs (one
        // stack for actions, and a second stack for return values).
        enum Action<'a> {
            /// Pushes `Up(op)` followed by `Down(c)` for each child
            Down(&'a Arc<TreeOp>),
            /// Consumes imported trees from the stack and pushes a new tree
            Up(&'a Arc<TreeOp>),
            /// Pops the latest axis frame
            Pop,
            /// Pops the latest affine frame
            PopAffine,
        }
        let mut axes = vec![(self.x(), self.y(), self.z())];
        let mut todo = vec![Action::Down(tree.arc())];
        let mut stack = vec![];
        let mut affine: Vec<Matrix4<f32>> = vec![];

        // Cache of TreeOp -> Node mapping under a particular frame (axes)
        //
        // This isn't required for correctness, but can be a speed optimization
        // (because it means we don't have to walk the same tree twice).
        let mut seen = HashMap::new();

        while let Some(t) = todo.pop() {
            match t {
                Action::Down(t) => {
                    // If we've already seen this TreeOp with these axes, then
                    // we can return the previous Node.
                    if matches!(
                        t.as_ref(),
                        TreeOp::Unary(..) | TreeOp::Binary(..)
                    ) && let Some(p) =
                        seen.get(&(*axes.last().unwrap(), Arc::as_ptr(t)))
                    {
                        stack.push(*p);
                        continue;
                    }
                    match t.as_ref() {
                        TreeOp::Const(c) => {
                            stack.push(self.constant(*c));
                        }
                        TreeOp::Input(s) => {
                            let axes = axes.last().unwrap();
                            stack.push(match *s {
                                Var::X => axes.0,
                                Var::Y => axes.1,
                                Var::Z => axes.2,
                                v @ Var::V(..) => self.var(v),
                            });
                        }
                        TreeOp::Unary(_op, arg) => {
                            todo.push(Action::Up(t));
                            todo.push(Action::Down(arg));
                        }
                        TreeOp::Binary(_op, lhs, rhs) => {
                            todo.push(Action::Up(t));
                            todo.push(Action::Down(lhs));
                            todo.push(Action::Down(rhs));
                        }
                        TreeOp::RemapAxes { target: _, x, y, z } => {
                            // Action::Up(t) does the remapping and target eval
                            todo.push(Action::Up(t));
                            todo.push(Action::Down(x));
                            todo.push(Action::Down(y));
                            todo.push(Action::Down(z));
                        }
                        TreeOp::RemapAffine { target, mat } => {
                            let prev = affine
                                .last()
                                .cloned()
                                .unwrap_or(Matrix4::identity());
                            let mat = prev * mat.to_homogeneous();

                            // Push either an affine frame or an axis frame,
                            // depending on whether the target is also affine
                            if matches!(&**target, TreeOp::RemapAffine { .. }) {
                                affine.push(mat);
                                todo.push(Action::PopAffine);
                            } else {
                                let (x, y, z) = axes.last().unwrap();
                                let mut out = [None; 3];
                                for i in 0..3 {
                                    let a = self.mul(mat[(i, 0)], *x);
                                    let b = self.mul(mat[(i, 1)], *y);
                                    let c = self.mul(mat[(i, 2)], *z);
                                    let d = self.constant(mat[(i, 3)]);
                                    let ab = self.add(a, b);
                                    let cd = self.add(c, d);
                                    out[i] = Some(self.add(ab, cd));
                                }
                                let [x, y, z] = out.map(Option::unwrap);
                                axes.push((x, y, z));
                                todo.push(Action::Pop);
                            }
                            todo.push(Action::Down(target));
                        }
                    }
                }
                Action::Up(t) => {
                    match t.as_ref() {
                        TreeOp::Const(..)
                        | TreeOp::Input(..)
                        | TreeOp::RemapAffine { .. } => unreachable!(),
                        TreeOp::Unary(op, ..) => {
                            let arg = stack.pop().unwrap();
                            let out = self.op_unary(arg, *op);
                            stack.push(out);
                        }
                        TreeOp::Binary(op, ..) => {
                            let lhs = stack.pop().unwrap();
                            let rhs = stack.pop().unwrap();
                            // Call individual builders to apply optimizations
                            let out = match op {
                                BinaryOpcode::Add => self.add(lhs, rhs),
                                BinaryOpcode::Sub => self.sub(lhs, rhs),
                                BinaryOpcode::Mul => self.mul(lhs, rhs),
                                BinaryOpcode::Div => self.div(lhs, rhs),
                                BinaryOpcode::Atan => self.atan2(lhs, rhs),
                                BinaryOpcode::Min => self.min(lhs, rhs),
                                BinaryOpcode::Max => self.max(lhs, rhs),
                                BinaryOpcode::Compare => self.compare(lhs, rhs),
                                BinaryOpcode::Mix => self.mix(lhs, rhs),
                                BinaryOpcode::Mod => self.modulo(lhs, rhs),
                                BinaryOpcode::And => self.and(lhs, rhs),
                                BinaryOpcode::Or => self.or(lhs, rhs),
                            };
                            if Arc::strong_count(t) > 1 {
                                seen.insert(
                                    (*axes.last().unwrap(), Arc::as_ptr(t)),
                                    out,
                                );
                            }
                            stack.push(out);
                        }
                        TreeOp::RemapAxes { target, .. } => {
                            let x = stack.pop().unwrap();
                            let y = stack.pop().unwrap();
                            let z = stack.pop().unwrap();
                            axes.push((x, y, z));
                            todo.push(Action::Pop);
                            todo.push(Action::Down(target));
                        }
                    }
                    // Update the cache with the new tree, if relevant
                    //
                    // The `strong_count` check is a rough heuristic to avoid
                    // caching if there's only a single owner of the tree.  This
                    // isn't perfect, but it doesn't need to be for correctness.
                    if matches!(
                        t.as_ref(),
                        TreeOp::Unary(..) | TreeOp::Binary(..)
                    ) && Arc::strong_count(t) > 1
                    {
                        seen.insert(
                            (*axes.last().unwrap(), Arc::as_ptr(t)),
                            *stack.last().unwrap(),
                        );
                    }
                }
                Action::Pop => {
                    axes.pop().unwrap();
                }
                Action::PopAffine => {
                    affine.pop().unwrap();
                }
            }
        }
        assert_eq!(stack.len(), 1);
        stack.pop().unwrap()
    }

    /// Converts from a context-specific node into a standalone [`Tree`]
    pub fn export(&self, n: Node<'id>) -> Tree {
        // Do recursion on the heap to avoid stack overflows for deep trees
        enum Action<'a> {
            /// Pushes `Up(n)` followed by `Down(n)` for each child
            Down(Node<'a>),
            /// Consumes trees from the stack and pushes a new tree
            Up(Node<'a>, Op<'a>),
        }
        let mut todo = vec![Action::Down(n)];
        let mut stack = vec![];

        // Cache of Node -> Tree mapping, for Tree deduplication
        let mut seen: HashMap<Node<'id>, Tree> = HashMap::new();

        while let Some(t) = todo.pop() {
            match t {
                Action::Down(n) => {
                    // If we've already seen this TreeOp with these axes, then
                    // we can return the previous Node.
                    if let Some(p) = seen.get(&n) {
                        stack.push(p.clone());
                        continue;
                    }
                    let op = self.get_op(n);
                    match op {
                        Op::Const(c) => {
                            let t = Tree::from(c.0);
                            seen.insert(n, t.clone());
                            stack.push(t);
                        }
                        Op::Input(v) => {
                            let t = Tree::from(*v);
                            seen.insert(n, t.clone());
                            stack.push(t);
                        }
                        Op::Unary(_op, arg) => {
                            todo.push(Action::Up(n, *op));
                            todo.push(Action::Down(*arg));
                        }
                        Op::Binary(_op, lhs, rhs) => {
                            todo.push(Action::Up(n, *op));
                            todo.push(Action::Down(*lhs));
                            todo.push(Action::Down(*rhs));
                        }
                    }
                }
                Action::Up(n, op) => match op {
                    Op::Const(..) | Op::Input(..) => unreachable!(),
                    Op::Unary(op, ..) => {
                        let arg = stack.pop().unwrap();
                        let out =
                            Tree::from(TreeOp::Unary(op, arg.arc().clone()));
                        seen.insert(n, out.clone());
                        stack.push(out);
                    }
                    Op::Binary(op, ..) => {
                        let lhs = stack.pop().unwrap();
                        let rhs = stack.pop().unwrap();
                        let out = Tree::from(TreeOp::Binary(
                            op,
                            lhs.arc().clone(),
                            rhs.arc().clone(),
                        ));
                        seen.insert(n, out.clone());
                        stack.push(out);
                    }
                },
            }
        }
        assert_eq!(stack.len(), 1);
        stack.pop().unwrap()
    }

    /// Takes the symbolic derivative of a node with respect to a variable
    pub fn deriv(&mut self, n: Node<'id>, v: Var) -> Node<'id> {
        // Do recursion on the heap to avoid stack overflows for deep trees
        enum Action<'a> {
            /// Pushes `Up(n)` followed by `Down(n)` for each child
            Down(Node<'a>),
            /// Consumes trees from the stack and pushes a new tree
            Up(Node<'a>, Op<'a>),
        }
        let mut todo = vec![Action::Down(n)];
        let mut stack = vec![];
        let zero = self.constant(0.0);

        // Cache of Node -> Node mapping, for deduplication
        let mut seen: HashMap<Node, Node> = HashMap::new();

        while let Some(t) = todo.pop() {
            match t {
                Action::Down(n) => {
                    // If we've already seen this TreeOp with these axes, then
                    // we can return the previous Node.
                    if let Some(p) = seen.get(&n) {
                        stack.push(*p);
                        continue;
                    }
                    let op = *self.get_op(n);
                    match op {
                        Op::Const(_c) => {
                            seen.insert(n, zero);
                            stack.push(zero);
                        }
                        Op::Input(u) => {
                            let z =
                                if v == u { self.constant(1.0) } else { zero };
                            seen.insert(n, z);
                            stack.push(z);
                        }
                        Op::Unary(_op, arg) => {
                            todo.push(Action::Up(n, op));
                            todo.push(Action::Down(arg));
                        }
                        Op::Binary(_op, lhs, rhs) => {
                            todo.push(Action::Up(n, op));
                            todo.push(Action::Down(lhs));
                            todo.push(Action::Down(rhs));
                        }
                    }
                }
                Action::Up(n, op) => match op {
                    Op::Const(..) | Op::Input(..) => unreachable!(),
                    Op::Unary(op, v_arg) => {
                        let d_arg = stack.pop().unwrap();
                        let out = match op {
                            UnaryOpcode::Neg => self.neg(d_arg),
                            UnaryOpcode::Abs => {
                                let cond = self.less_than(v_arg, zero);
                                let pos = d_arg;
                                let neg = self.neg(d_arg);
                                self.if_nonzero_else(cond, neg, pos)
                            }
                            UnaryOpcode::Recip => {
                                let a = self.square(v_arg);
                                let b = self.neg(d_arg);
                                self.div(b, a)
                            }
                            UnaryOpcode::Sqrt => {
                                let v = self.mul(n, 2.0);
                                self.div(d_arg, v)
                            }
                            UnaryOpcode::Square => {
                                let v = self.mul(d_arg, v_arg);
                                self.mul(2.0, v)
                            }

                            // Discontinuous operations don't have Dirac deltas
                            UnaryOpcode::Floor
                            | UnaryOpcode::Ceil
                            | UnaryOpcode::Rand
                            | UnaryOpcode::Round => zero,

                            UnaryOpcode::Sin => {
                                let c = self.cos(v_arg);
                                self.mul(c, d_arg)
                            }

                            UnaryOpcode::Cos => {
                                let s = self.sin(v_arg);
                                let s = self.neg(s);
                                self.mul(s, d_arg)
                            }

                            UnaryOpcode::Tan => {
                                let c = self.cos(v_arg);
                                let c = self.square(c);
                                self.div(d_arg, c)
                            }

                            UnaryOpcode::Asin => {
                                let v = self.square(v_arg);
                                let v = self.sub(1.0, v);
                                let v = self.sqrt(v);
                                self.div(d_arg, v)
                            }
                            UnaryOpcode::Acos => {
                                let v = self.square(v_arg);
                                let v = self.sub(1.0, v);
                                let v = self.sqrt(v);
                                let v = self.neg(v);
                                self.div(d_arg, v)
                            }
                            UnaryOpcode::Atan => {
                                let v = self.square(v_arg);
                                let v = self.add(1.0, v);
                                self.div(d_arg, v)
                            }
                            UnaryOpcode::Exp => self.mul(n, d_arg),
                            UnaryOpcode::Ln => self.div(d_arg, v_arg),
                            UnaryOpcode::Not => zero,
                        };
                        seen.insert(n, out);
                        stack.push(out);
                    }
                    Op::Binary(op, v_lhs, v_rhs) => {
                        let d_lhs = stack.pop().unwrap();
                        let d_rhs = stack.pop().unwrap();
                        let out = match op {
                            BinaryOpcode::Add => self.add(d_lhs, d_rhs),
                            BinaryOpcode::Sub => self.sub(d_lhs, d_rhs),
                            BinaryOpcode::Mul => {
                                let a = self.mul(d_lhs, v_rhs);
                                let b = self.mul(v_lhs, d_rhs);
                                self.add(a, b)
                            }
                            BinaryOpcode::Div => {
                                let v = self.square(v_rhs);
                                let a = self.mul(v_rhs, d_lhs);
                                let b = self.mul(v_lhs, d_rhs);
                                let c = self.sub(a, b);
                                self.div(c, v)
                            }
                            BinaryOpcode::Atan => {
                                let a = self.square(v_lhs);
                                let b = self.square(v_rhs);
                                let d = self.add(a, b);

                                let a = self.mul(v_rhs, d_lhs);
                                let b = self.mul(v_lhs, d_rhs);
                                let v = self.sub(a, b);
                                self.div(v, d)
                            }
                            BinaryOpcode::Min => {
                                let cond = self.less_than(v_rhs, v_lhs);
                                self.if_nonzero_else(cond, d_rhs, d_lhs)
                            }
                            BinaryOpcode::Max => {
                                let cond = self.less_than(v_rhs, v_lhs);
                                self.if_nonzero_else(cond, d_lhs, d_rhs)
                            }
                            BinaryOpcode::Compare => zero,
                            BinaryOpcode::Mod => {
                                let e = self.div(v_lhs, v_rhs);
                                let q = self.floor(e);

                                // XXX
                                // (we don't actually have %, so hack it from
                                // `modulo`, which is actually `rem_euclid`)
                                // ???
                                let m = self.modulo(q, v_rhs);
                                let cond = self.less_than(q, zero);
                                let offset =
                                    self.if_nonzero_else(cond, v_rhs, zero);
                                let m = self.sub(m, offset);

                                // Torn from the div_euclid implementation
                                let outer = self.less_than(m, zero);
                                let inner = self.less_than(zero, v_rhs);
                                let qa = self.sub(q, 1.0);
                                let qb = self.add(q, 1.0);
                                let inner = self.if_nonzero_else(inner, qa, qb);
                                let e = self.if_nonzero_else(outer, inner, q);

                                let v = self.mul(d_rhs, e);
                                self.sub(d_lhs, v)
                            }
                            BinaryOpcode::And => {
                                let cond = self.compare(v_lhs, zero);
                                self.if_nonzero_else(cond, d_rhs, d_lhs)
                            }
                            BinaryOpcode::Or => {
                                let cond = self.compare(v_lhs, zero);
                                self.if_nonzero_else(cond, d_lhs, d_rhs)
                            }
                            BinaryOpcode::Mix => zero,
                        };
                        seen.insert(n, out);
                        stack.push(out);
                    }
                },
            }
        }
        assert_eq!(stack.len(), 1);
        stack.pop().unwrap()
    }

    /// Builds a context without a lifetime brand
    ///
    /// <div class="warning">
    ///
    /// This is **not recommended**; see the [`Context` docstring](Context) for
    /// a detailed explanation.  It exists as a backdoor for library users who
    /// need a long-lived `Context`.  If you find yourself using it, please open
    /// an issue to discuss your specific architecture!
    ///
    /// </div>
    ///
    /// The compiler cannot check that nodes from this context will only be used
    /// with this context; the example below compiles then panics at runtime:
    ///
    /// ```should_panic
    /// # use fidget_core::context::Context;
    /// let mut ctx_a = Context::new_without_node_safety();
    /// let mut ctx_b = Context::new_without_node_safety();
    /// let x = ctx_a.x();
    /// ctx_b.get_op(x); // runtime panic
    /// ```
    ///
    /// It is also possible for this kind of context to silently return invalid
    /// nodes:
    ///
    /// ```
    /// # use fidget_core::{context::{Op, Context}, var::Var};
    /// let mut ctx_a = Context::new_without_node_safety();
    /// let mut ctx_b = Context::new_without_node_safety();
    /// let x = ctx_a.x();
    /// let y = ctx_b.y();
    /// assert_eq!(ctx_b.get_op(x), &Op::Input(Var::Y)); // uh oh!
    /// ```
    ///
    /// Note that the compiler will still protect you from using unbranded nodes
    /// in a branded context, e.g. this will fail to compile:
    ///
    /// ```compile_fail
    /// # use fidget_core::context::Context;
    /// let mut ctx_a = Context::new_without_node_safety();
    /// let x = ctx_a.x();
    /// Context::with_ctx(|mut ctx_b| {
    ///     ctx_b.get_op(x);
    /// });
    /// ```
    pub fn new_without_node_safety() -> Self {
        Self {
            ops: vec![],
            rank: vec![],
            index: HashMap::new(),
            _brand: std::marker::PhantomData,
        }
    }
}

/// Error type for [`Context::from_text`] and [`Tree::from_text`]
#[derive(thiserror::Error, Debug)]
pub enum ParseError {
    /// Unknown opcode {0}
    #[error("unknown opcode {0}")]
    UnknownOpcode(String),

    /// Unknown variable {0}
    #[error("unknown variable {0}")]
    UnknownVariable(String),

    /// Empty file
    #[error("empty file")]
    EmptyFile,
}

/// Error during tree-walking evaluation
#[derive(thiserror::Error, Debug)]
pub enum EvalError {
    /// Variable is missing in the evaluation map
    #[error("variable {0} is missing in the evaluation map")]
    MissingVar(Var),
}

////////////////////////////////////////////////////////////////////////////////
/// Helper trait for things that can be converted into a [`Node`] given a
/// [`Context`].
///
/// This trait allows you to write
/// ```
/// # use fidget_core::context::Context;
/// Context::with_ctx(|mut ctx| {
///     let x = ctx.x();
///     let sum = ctx.add(x, 1.0);
///     // do something with sum here
/// });
/// ```
/// instead of the more verbose
/// ```
/// # use fidget_core::context::Context;
/// Context::with_ctx(|mut ctx| {
///     let x = ctx.x();
///     let num = ctx.constant(1.0);
///     let sum = ctx.add(x, num);
///     // do something with sum here
/// });
/// ```
pub trait IntoNode<'id> {
    /// Converts the given values into a node
    fn into_node(self, ctx: &mut Context<'id>) -> Node<'id>;
}

impl<'id> IntoNode<'id> for Node<'id> {
    fn into_node(self, _ctx: &mut Context<'id>) -> Node<'id> {
        self
    }
}

impl<'id> IntoNode<'id> for f32 {
    fn into_node(self, ctx: &mut Context<'id>) -> Node<'id> {
        ctx.constant(self)
    }
}

////////////////////////////////////////////////////////////////////////////////

#[cfg(test)]
mod test {
    use super::*;
    use crate::vm::VmData;

    // This can't be in a doctest, because it uses a private function
    #[test]
    fn test_get_op() {
        Context::with_ctx(|mut ctx| {
            let x = ctx.x();
            let op_x = ctx.get_op(x);
            assert!(matches!(op_x, Op::Input(_)));
        });
    }

    #[test]
    fn test_ring() {
        let tape = Context::with_ctx(|mut ctx| {
            let c0 = ctx.constant(0.5);
            let x = ctx.x();
            let y = ctx.y();
            let x2 = ctx.square(x);
            let y2 = ctx.square(y);
            let r = ctx.add(x2, y2);
            let c6 = ctx.sub(r, c0);
            let c7 = ctx.constant(0.25);
            let c8 = ctx.sub(c7, r);
            let c9 = ctx.max(c8, c6);

            VmData::<255>::from_context(&ctx, &[c9])
        });
        assert_eq!(tape.len(), 9);
        assert_eq!(tape.vars.len(), 2);
    }

    #[test]
    fn node_rank() {
        Context::with_ctx(|mut ctx| {
            let c0 = ctx.constant(0.5);
            let x = ctx.x();
            let y = ctx.y();
            let x2 = ctx.square(x);
            let y2 = ctx.square(y);
            let r = ctx.add(x2, y2);
            let c6 = ctx.sub(r, c0);
            let c7 = ctx.constant(0.25);
            let c8 = ctx.sub(c7, r);
            let c9 = ctx.max(c8, c6);
            assert_eq!(ctx.get_rank(c0), 0);
            assert_eq!(ctx.get_rank(x), 0);
            assert_eq!(ctx.get_rank(y), 0);
            assert_eq!(ctx.get_rank(x2), 1);
            assert_eq!(ctx.get_rank(y2), 1);
            assert_eq!(ctx.get_rank(r), 2);
            assert_eq!(ctx.get_rank(c6), 3);
            assert_eq!(ctx.get_rank(c7), 0);
            assert_eq!(ctx.get_rank(c8), 3);
            assert_eq!(ctx.get_rank(c9), 4);
        });
    }

    #[test]
    fn tree_bias() {
        Context::with_ctx(|mut ctx| {
            let x = ctx.x();
            let y = ctx.y();
            let a = ctx.add(y, 1.0);
            let max = ctx.max(x, a);
            let op = ctx.get_op(max);
            let Op::Binary(BinaryOpcode::Max, lhs, rhs) = op else {
                panic!("expected max, got {op:?}");
            };
            assert_eq!(*lhs, a); // a has rank 1
            assert_eq!(*rhs, x); // x has rank 0
        });
    }

    #[test]
    fn test_dupe() {
        Context::with_ctx(|mut ctx| {
            let x = ctx.x();
            let x_squared = ctx.mul(x, x);

            let tape = VmData::<255>::from_context(&ctx, &[x_squared]);
            assert_eq!(tape.len(), 3); // x, square, output
            assert_eq!(tape.vars.len(), 1);
        });
    }

    #[test]
    fn test_export() {
        Context::with_ctx(|mut ctx| {
            let x = ctx.x();
            let s = ctx.sin(x);
            let c = ctx.cos(x);
            let sum = ctx.add(s, c);
            let t = ctx.export(sum);
            if let TreeOp::Binary(BinaryOpcode::Add, lhs, rhs) = &*t {
                match (&**lhs, &**rhs) {
                    (
                        TreeOp::Unary(UnaryOpcode::Sin, x1),
                        TreeOp::Unary(UnaryOpcode::Cos, x2),
                    ) => {
                        assert_eq!(Arc::as_ptr(x1), Arc::as_ptr(x2));
                        let TreeOp::Input(Var::X) = &**x1 else {
                            panic!("invalid X: {x1:?}");
                        };
                    }
                    _ => panic!("invalid lhs / rhs: {lhs:?} {rhs:?}"),
                }
            } else {
                panic!("unexpected opcode {t:?}");
            }
        });
    }

    #[test]
    fn import_optimization() {
        let t = Tree::x() + 0;
        Context::with_ctx(|mut ctx| {
            let root = ctx.import(&t);
            assert_eq!(ctx.get_op(root), &Op::Input(Var::X));
        });
    }
}
