//! Context-free math trees
use super::op::{BinaryOpcode, UnaryOpcode};
use crate::{
    context::{Context, EvalError, NotAVar, ParseError},
    var::Var,
};
use ordered_float::OrderedFloat;
use std::{
    cmp::Ordering,
    collections::{HashMap, HashSet, hash_map::DefaultHasher},
    hash::Hasher,
    io::{BufRead, BufReader, Read},
    sync::Arc,
};

/// Opcode type for trees
///
/// This is equivalent to [`Op`](crate::context::Op), but also includes the
/// [`RemapAxes`](TreeOp::RemapAxes) and [`TreeOp::RemapAffine`] operations for
/// lazy remapping.
#[derive(Debug)]
#[allow(missing_docs)]
pub enum TreeOp {
    /// Input (an arbitrary [`Var`])
    Input(Var),
    Const(f32),
    Binary(BinaryOpcode, Arc<TreeOp>, Arc<TreeOp>),
    Unary(UnaryOpcode, Arc<TreeOp>),
    /// Lazy remapping of trees
    ///
    /// When imported into a `Context`, all `x/y/z` clauses within `target` will
    /// be replaced with the provided `x/y/z` trees.
    ///
    /// If the transform is affine, then `RemapAffine` should be preferred,
    /// because it flattens sequences of affine transformations.
    RemapAxes {
        target: Arc<TreeOp>,
        x: Arc<TreeOp>,
        y: Arc<TreeOp>,
        z: Arc<TreeOp>,
    },
    /// Lazy affine transforms
    ///
    /// When imported into a `Context`, the `x/y/z` clauses within `target` will
    /// be transformed with the provided affine matrix.
    RemapAffine {
        target: Arc<TreeOp>,
        mat: nalgebra::Affine3<f32>,
    },
}

impl Drop for TreeOp {
    fn drop(&mut self) {
        // Early exit for TreeOps which have limited recursion
        if self.eligible_for_fast_drop() {
            return;
        }

        let mut todo = vec![std::mem::replace(self, TreeOp::Const(0.0))];
        let empty = Arc::new(TreeOp::Const(0.0));
        while let Some(mut t) = todo.pop() {
            for t in t.iter_children_mut() {
                let arg = std::mem::replace(t, empty.clone());
                todo.extend(Arc::into_inner(arg));
            }
            drop(t);
        }
    }
}

/// `TreeOp` equality uses [`OrderedFloat`] semantics for comparisons
///
/// This is subtle, but it ensures consistent behavior while using pointer
/// equality for short-circuiting recursive checks.  If we instead used standard
/// floating-point semantics, two `NAN` trees would be considered equal if one
/// is a clone of the other (due to pointer equality) but unequal if they were
/// constructed separately (due to float semantics).
///
/// In addition, this makes equality reflexive, allowing us to implement `Eq`
/// (and to store values in hashmaps).
impl PartialEq for TreeOp {
    fn eq(&self, other: &Self) -> bool {
        // Allocation-free path if the pointers are identical
        if std::ptr::eq(self, other) {
            return true;
        }

        // Cache of pointer pairs which are known to be equal.  We only put
        // pairs into this hash if they're both shared (having > 1 strong
        // reference); if they're unique, then by definition we won't see them
        // again and there's no point in growing the hash.
        let mut seen = HashSet::new();

        // Heap recursion using a `Vec`, to avoid blowing up the stack
        let mut todo = vec![(self, other, false)];
        while let Some((a, b, shared)) = todo.pop() {
            // Pointer equality lets us short-circuit deep checks
            if std::ptr::eq(a, b) {
                continue;
            }

            // Similarly, we can memoize comparisons and skip once we've seen a
            // particular pointer pair (because we would have returned `false`
            // if they did not match).  We normalize by sorting the pointers;
            // if we've seen `a == b`, then we can also skip `b == a`.  This
            // only happens if both trees come from shared Arc pointers, because
            // otherwise it's not possible.
            let a_ptr = a as *const TreeOp;
            let b_ptr = b as *const TreeOp;
            if shared && !seen.insert((a_ptr.min(b_ptr), a_ptr.max(b_ptr))) {
                continue;
            }

            // Otherwise, we check opcodes then recurse
            match (a, b) {
                (TreeOp::Input(a), TreeOp::Input(b)) => {
                    if *a != *b {
                        return false;
                    }
                }
                (TreeOp::Const(a), TreeOp::Const(b)) => {
                    if OrderedFloat(*a) != OrderedFloat(*b) {
                        return false;
                    }
                }
                (TreeOp::Unary(op_a, ..), TreeOp::Unary(op_b, ..)) => {
                    if *op_a != *op_b {
                        return false;
                    }
                }
                (TreeOp::Binary(op_a, ..), TreeOp::Binary(op_b, ..)) => {
                    if *op_a != *op_b {
                        return false;
                    }
                }
                (TreeOp::RemapAxes { .. }, TreeOp::RemapAxes { .. }) => {
                    // No non-recursive state to compare
                }
                (
                    TreeOp::RemapAffine { mat: mat_a, .. },
                    TreeOp::RemapAffine { mat: mat_b, .. },
                ) => {
                    if mat_a
                        .matrix()
                        .iter()
                        .zip(mat_b.matrix().iter())
                        .any(|(a, b)| OrderedFloat(*a) != OrderedFloat(*b))
                    {
                        return false;
                    }
                }
                _ => return false,
            }
            todo.extend(a.iter_children().zip(b.iter_children()).map(
                |(a, b)| {
                    let shared =
                        Arc::strong_count(a) > 1 && Arc::strong_count(b) > 1;
                    (a.as_ref(), b.as_ref(), shared)
                },
            ))
        }
        true
    }
}

impl Eq for TreeOp {}

impl TreeOp {
    /// Checks whether the given tree is eligible for fast dropping
    ///
    /// Fast dropping uses the normal `Drop` implementation, which recurses on
    /// the stack and can overflow for deep trees.  A recursive tree is only
    /// eligible for fast dropping if all of its children are non-recursive.
    fn eligible_for_fast_drop(&self) -> bool {
        self.iter_children().all(|c| c.does_not_recurse())
    }

    /// Returns `true` if the given child does not recurse
    fn does_not_recurse(&self) -> bool {
        matches!(self, TreeOp::Const(..) | TreeOp::Input(..))
    }

    fn iter_children(&self) -> impl Iterator<Item = &Arc<TreeOp>> {
        match self {
            TreeOp::Const(..) | TreeOp::Input(..) => [None, None, None, None],
            TreeOp::Unary(_op, arg) => [Some(arg), None, None, None],
            TreeOp::Binary(_op, lhs, rhs) => [Some(lhs), Some(rhs), None, None],
            TreeOp::RemapAxes { target, x, y, z } => {
                [Some(target), Some(x), Some(y), Some(z)]
            }
            TreeOp::RemapAffine { target, .. } => {
                [Some(target), None, None, None]
            }
        }
        .into_iter()
        .flatten()
    }

    fn iter_children_mut(&mut self) -> impl Iterator<Item = &mut Arc<TreeOp>> {
        match self {
            TreeOp::Const(..) | TreeOp::Input(..) => [None, None, None, None],
            TreeOp::Unary(_op, arg) => [Some(arg), None, None, None],
            TreeOp::Binary(_op, lhs, rhs) => [Some(lhs), Some(rhs), None, None],
            TreeOp::RemapAxes { target, x, y, z } => {
                [Some(target), Some(x), Some(y), Some(z)]
            }
            TreeOp::RemapAffine { target, .. } => {
                [Some(target), None, None, None]
            }
        }
        .into_iter()
        .flatten()
    }
}

impl std::hash::Hash for TreeOp {
    fn hash<H: std::hash::Hasher>(&self, state: &mut H) {
        // Heap-based recursion, to avoid blowing up the stack on deep trees
        enum Action<'a> {
            Down { t: &'a TreeOp, shared: bool },
            Up { t: &'a TreeOp, shared: bool },
        }
        let mut todo = vec![Action::Down {
            t: self,
            shared: false,
        }];
        let mut cache: HashMap<*const TreeOp, u64> = HashMap::new();
        let mut stack = vec![];
        while let Some(t) = todo.pop() {
            match t {
                Action::Down { t, shared } => {
                    if shared && let Some(v) = cache.get(&(t as *const _)) {
                        stack.push(*v);
                    } else {
                        todo.push(Action::Up { t, shared });
                        todo.extend(t.iter_children().map(|t| Action::Down {
                            t: t.as_ref(),
                            shared: Arc::strong_count(t) > 1,
                        }));
                    }
                }
                Action::Up { t, shared } => {
                    // Build a local hash for this node
                    let mut hasher = DefaultHasher::new();
                    std::mem::discriminant(t).hash(&mut hasher);
                    match t {
                        TreeOp::Input(i) => i.hash(&mut hasher),
                        TreeOp::Const(v) => OrderedFloat(*v).hash(&mut hasher),
                        TreeOp::Binary(op, _lhs, _rhs) => op.hash(&mut hasher),
                        TreeOp::Unary(op, _arg) => op.hash(&mut hasher),
                        TreeOp::RemapAxes { .. } => {
                            // no non-recursive state, so nothing to hash
                        }
                        TreeOp::RemapAffine { target: _, mat } => mat
                            .matrix()
                            .iter()
                            .for_each(|f| OrderedFloat(*f).hash(&mut hasher)),
                    }
                    // At this point, all children must have been hashed and
                    // pushed to the stack.
                    for _ in t.iter_children() {
                        stack.pop().unwrap().hash(&mut hasher);
                    }
                    let h = hasher.finish();
                    if shared {
                        cache.insert(t as *const _, h);
                    }
                    stack.push(h);
                }
            }
        }
        stack.pop().unwrap().hash(state);
        assert!(stack.is_empty());
    }
}

impl From<f32> for Tree {
    fn from(v: f32) -> Tree {
        Tree::constant(v)
    }
}

impl From<i32> for Tree {
    fn from(v: i32) -> Tree {
        Tree::constant(v as f32)
    }
}

impl From<Var> for Tree {
    fn from(v: Var) -> Tree {
        Tree(Arc::new(TreeOp::Input(v)))
    }
}

impl From<TreeOp> for Tree {
    fn from(t: TreeOp) -> Tree {
        Tree(Arc::new(t))
    }
}

/// Owned handle for a standalone math tree
///
/// Note that trees use [`OrderedFloat`] semantics for comparisons and hashing,
/// not floating-point semantics.  This makes it possible to quickly compare
/// trees by checking inner [`TreeOp`] pointer equality, and makes equality
/// reflexive (so that trees can derive `Eq` instead of just `PartialEq`).  It
/// would be surprising if this mattered to anyone, because it only affects
/// behavior around `NAN` values, and storing `NAN` values in a tree constant or
/// transform matrix would be a strange thing to do.
#[derive(Clone, Debug, PartialEq, Eq, Hash, facet::Facet)]
pub struct Tree(#[facet(opaque)] Arc<TreeOp>);

impl std::ops::Deref for Tree {
    type Target = TreeOp;
    fn deref(&self) -> &Self::Target {
        &self.0
    }
}

impl Tree {
    /// Returns an `(x, y, z)` tuple
    pub fn axes() -> (Self, Self, Self) {
        (Self::x(), Self::y(), Self::z())
    }

    /// Returns a pointer to the inner [`TreeOp`]
    ///
    /// This can be used as a strong (but not unique) identity.
    pub fn as_ptr(&self) -> *const TreeOp {
        Arc::as_ptr(&self.0)
    }

    /// Shallow (pointer) equality check
    pub fn ptr_eq(&self, other: &Self) -> bool {
        std::ptr::eq(self.as_ptr(), other.as_ptr())
    }

    /// Borrow the inner `Arc<TreeOp>`
    pub(crate) fn arc(&self) -> &Arc<TreeOp> {
        &self.0
    }

    /// Remaps the axes of the given tree
    ///
    /// If the mapping is affine, then [`remap_affine`](Self::remap_affine)
    /// should be preferred.
    ///
    /// The remapping is lazy; it is not evaluated until the tree is imported
    /// into a `Context`.
    pub fn remap_xyz(&self, x: Tree, y: Tree, z: Tree) -> Tree {
        Self(Arc::new(TreeOp::RemapAxes {
            target: self.0.clone(),
            x: x.0,
            y: y.0,
            z: z.0,
        }))
    }

    /// Performs an affine remapping of the given tree
    ///
    /// The remapping is lazy; it is not evaluated until the tree is imported
    /// into a `Context`.
    pub fn remap_affine(&self, mat: nalgebra::Affine3<f32>) -> Tree {
        // Flatten affine trees
        let out = match &*self.0 {
            TreeOp::RemapAffine { target, mat: next } => TreeOp::RemapAffine {
                target: target.clone(),
                mat: next * mat,
            },
            _ => TreeOp::RemapAffine {
                target: self.0.clone(),
                mat,
            },
        };
        Self(out.into())
    }

    /// Returns the inner [`Var`] if this is an input tree, or `None`
    pub fn var(&self) -> Option<Var> {
        if let TreeOp::Input(v) = &*self.0 {
            Some(*v)
        } else {
            None
        }
    }

    /// Performs symbolic differentiation with respect to the given variable
    pub fn deriv(&self, v: Var) -> Tree {
        Context::with_ctx(|mut ctx| {
            let node = ctx.import(self);
            let d = ctx.deriv(node, v);
            ctx.export(d)
        })
    }

    /// Evaluates the given node with the provided values for X, Y, and Z.
    ///
    /// This is inefficient because it constructs a
    /// [`VmFunction`](crate::vm::VmFunction) under the hood (and then discards
    /// it); if you will be doing many evaluations, consider building a
    /// [`Shape`](crate::shape::Shape) of some kind and using its evaluators
    /// instead.
    ///
    /// ```
    /// # use fidget_core::context::Tree;
    /// let op = Tree::x() * Tree::y() / Tree::z();
    /// let v = op.eval_xyz(3.0, 5.0, 2.0).unwrap();
    /// assert_eq!(v, 7.5); // (3.0 * 5.0) / 2.0
    /// ```
    pub fn eval_xyz(&self, x: f32, y: f32, z: f32) -> Result<f32, EvalError> {
        Context::with_ctx(|mut ctx| {
            let node = ctx.import(self);
            ctx.eval_xyz(node, x, y, z)
        })
    }

    /// Builds a node that returns the first node if this tree is not
    /// equal to zero, else returns the other node
    ///
    /// In other words, the result is `a` if `condition != 0`, otherwise the
    /// result is `b`.
    pub fn if_nonzero_else<A: Into<Tree>, B: Into<Tree>>(
        &self,
        a: A,
        b: B,
    ) -> Tree {
        let lhs = self.and(a);
        let rhs = self.not().and(b);
        lhs.or(rhs)
    }

    /// Raises this tree to the power of an integer using exponentiation by squaring
    pub fn pow(&self, mut n: i64) -> Self {
        // TODO should this also be in `Context`?
        let mut x = match n.cmp(&0) {
            Ordering::Less => {
                n = -n;
                self.recip()
            }
            Ordering::Equal => {
                return Tree::from(1.0);
            }
            Ordering::Greater => self.clone(),
        };
        let mut y: Option<Tree> = None;
        while n > 1 {
            if n % 2 == 1 {
                y = match y {
                    Some(y) => Some(x.clone() * y),
                    None => Some(x.clone()),
                };
                n -= 1;
            }
            x = x.square();
            n /= 2;
        }
        if let Some(y) = y {
            x *= y;
        }
        x
    }

    /// Parses a flat text representation of a math tree. For example, the
    /// circle `(- (+ (square x) (square y)) 1)` can be parsed from
    /// ```
    /// # use fidget_core::context::Tree;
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
    /// let tree = Tree::from_text(&mut txt.as_bytes()).unwrap();
    /// ```
    ///
    /// This representation is loosely defined and only intended for use in
    /// quick experiments.
    pub fn from_text<R: Read>(r: R) -> Result<Self, ParseError> {
        let reader = BufReader::new(r);
        let mut seen = HashMap::new();
        let mut last = None;

        for line in reader.lines().map(|line| line.unwrap()) {
            if line.is_empty() || line.starts_with('#') {
                continue;
            }
            let mut iter = line.split_whitespace();
            let i: String = iter.next().unwrap().to_owned();
            let opcode = iter.next().unwrap();

            let mut pop = || -> Result<Tree, ParseError> {
                let txt = iter.next().unwrap();
                seen.get(txt)
                    .cloned()
                    .ok_or_else(|| ParseError::UnknownVariable(txt.to_string()))
            };
            let node = match opcode {
                "const" => {
                    Tree::constant(iter.next().unwrap().parse().unwrap())
                }
                "var-x" => Tree::x(),
                "var-y" => Tree::y(),
                "var-z" => Tree::z(),
                "abs" => pop()?.abs(),
                "neg" => pop()?.neg(),
                "sqrt" => pop()?.sqrt(),
                "square" => pop()?.square(),
                "floor" => pop()?.floor(),
                "ceil" => pop()?.ceil(),
                "round" => pop()?.round(),
                "sin" => pop()?.sin(),
                "cos" => pop()?.cos(),
                "tan" => pop()?.tan(),
                "asin" => pop()?.asin(),
                "acos" => pop()?.acos(),
                "atan" => pop()?.atan(),
                "ln" => pop()?.ln(),
                "not" => pop()?.not(),
                "rand" => pop()?.rand(),
                "exp" => pop()?.exp(),
                "add" => pop()?.add(pop()?),
                "mul" => pop()?.mul(pop()?),
                "min" => pop()?.min(pop()?),
                "max" => pop()?.max(pop()?),
                "div" => pop()?.div(pop()?),
                "atan2" => pop()?.atan2(pop()?),
                "sub" => pop()?.sub(pop()?),
                "compare" => pop()?.compare(pop()?),
                "mod" => pop()?.modulo(pop()?),
                "and" => pop()?.and(pop()?),
                "or" => pop()?.or(pop()?),
                "mix" => pop()?.mix(pop()?),
                op => return Err(ParseError::UnknownOpcode(op.to_owned())),
            };
            seen.insert(i, node.clone());
            last = Some(node);
        }
        last.ok_or(ParseError::EmptyFile)
    }
}

impl TryFrom<Tree> for Var {
    type Error = NotAVar;
    fn try_from(t: Tree) -> Result<Var, NotAVar> {
        t.var().ok_or(NotAVar)
    }
}

/// See [`Context`](crate::Context) for documentation of these functions
#[allow(missing_docs)]
impl Tree {
    pub fn x() -> Self {
        Tree(Arc::new(TreeOp::Input(Var::X)))
    }
    pub fn y() -> Self {
        Tree(Arc::new(TreeOp::Input(Var::Y)))
    }
    pub fn z() -> Self {
        Tree(Arc::new(TreeOp::Input(Var::Z)))
    }
    pub fn constant(f: f32) -> Self {
        Tree(Arc::new(TreeOp::Const(f)))
    }
    fn op_unary(a: Tree, op: UnaryOpcode) -> Self {
        Tree(Arc::new(TreeOp::Unary(op, a.0)))
    }
    fn op_binary(a: Tree, b: Tree, op: BinaryOpcode) -> Self {
        Tree(Arc::new(TreeOp::Binary(op, a.0, b.0)))
    }
    pub fn square(&self) -> Self {
        Self::op_unary(self.clone(), UnaryOpcode::Square)
    }
    pub fn floor(&self) -> Self {
        Self::op_unary(self.clone(), UnaryOpcode::Floor)
    }
    pub fn ceil(&self) -> Self {
        Self::op_unary(self.clone(), UnaryOpcode::Ceil)
    }
    pub fn round(&self) -> Self {
        Self::op_unary(self.clone(), UnaryOpcode::Round)
    }
    pub fn sqrt(&self) -> Self {
        Self::op_unary(self.clone(), UnaryOpcode::Sqrt)
    }
    pub fn max<T: Into<Tree>>(&self, other: T) -> Self {
        Self::op_binary(self.clone(), other.into(), BinaryOpcode::Max)
    }
    pub fn min<T: Into<Tree>>(&self, other: T) -> Self {
        Self::op_binary(self.clone(), other.into(), BinaryOpcode::Min)
    }
    pub fn add<T: Into<Tree>>(&self, other: T) -> Self {
        Self::op_binary(self.clone(), other.into(), BinaryOpcode::Add)
    }
    pub fn sub<T: Into<Tree>>(&self, other: T) -> Self {
        Self::op_binary(self.clone(), other.into(), BinaryOpcode::Sub)
    }
    pub fn mul<T: Into<Tree>>(&self, other: T) -> Self {
        Self::op_binary(self.clone(), other.into(), BinaryOpcode::Mul)
    }
    pub fn div<T: Into<Tree>>(&self, other: T) -> Self {
        Self::op_binary(self.clone(), other.into(), BinaryOpcode::Div)
    }
    pub fn compare<T: Into<Tree>>(&self, other: T) -> Self {
        Self::op_binary(self.clone(), other.into(), BinaryOpcode::Compare)
    }
    pub fn mix<T: Into<Tree>>(&self, other: T) -> Self {
        Self::op_binary(self.clone(), other.into(), BinaryOpcode::Mix)
    }
    pub fn modulo<T: Into<Tree>>(&self, other: T) -> Self {
        Self::op_binary(self.clone(), other.into(), BinaryOpcode::Mod)
    }
    pub fn and<T: Into<Tree>>(&self, other: T) -> Self {
        Self::op_binary(self.clone(), other.into(), BinaryOpcode::And)
    }
    pub fn or<T: Into<Tree>>(&self, other: T) -> Self {
        Self::op_binary(self.clone(), other.into(), BinaryOpcode::Or)
    }
    pub fn atan2<T: Into<Tree>>(&self, other: T) -> Self {
        Self::op_binary(self.clone(), other.into(), BinaryOpcode::Atan)
    }
    pub fn neg(&self) -> Self {
        Self::op_unary(self.clone(), UnaryOpcode::Neg)
    }
    pub fn recip(&self) -> Self {
        Self::op_unary(self.clone(), UnaryOpcode::Recip)
    }
    pub fn sin(&self) -> Self {
        Self::op_unary(self.clone(), UnaryOpcode::Sin)
    }
    pub fn rand(&self) -> Tree {
        Self::op_unary(self.clone(), UnaryOpcode::Rand)
    }
    pub fn cos(&self) -> Self {
        Self::op_unary(self.clone(), UnaryOpcode::Cos)
    }
    pub fn tan(&self) -> Self {
        Self::op_unary(self.clone(), UnaryOpcode::Tan)
    }
    pub fn asin(&self) -> Self {
        Self::op_unary(self.clone(), UnaryOpcode::Asin)
    }
    pub fn acos(&self) -> Self {
        Self::op_unary(self.clone(), UnaryOpcode::Acos)
    }
    pub fn atan(&self) -> Self {
        Self::op_unary(self.clone(), UnaryOpcode::Atan)
    }
    pub fn exp(&self) -> Self {
        Self::op_unary(self.clone(), UnaryOpcode::Exp)
    }
    pub fn ln(&self) -> Self {
        Self::op_unary(self.clone(), UnaryOpcode::Ln)
    }
    pub fn not(&self) -> Self {
        Self::op_unary(self.clone(), UnaryOpcode::Not)
    }
    pub fn abs(&self) -> Self {
        Self::op_unary(self.clone(), UnaryOpcode::Abs)
    }
}

macro_rules! impl_binary {
    ($op:ident, $op_assign:ident, $base_fn:ident, $assign_fn:ident) => {
        impl<A: Into<Tree>> std::ops::$op<A> for Tree {
            type Output = Self;

            fn $base_fn(self, other: A) -> Self {
                Self::op_binary(self, other.into(), BinaryOpcode::$op)
            }
        }
        impl<A: Into<Tree>> std::ops::$op_assign<A> for Tree {
            fn $assign_fn(&mut self, other: A) {
                use std::ops::$op;
                let mut next = self.clone().$base_fn(other.into());
                std::mem::swap(self, &mut next);
            }
        }
        impl std::ops::$op<Tree> for f32 {
            type Output = Tree;
            fn $base_fn(self, other: Tree) -> Tree {
                Tree::op_binary(self.into(), other, BinaryOpcode::$op)
            }
        }
    };
}

impl_binary!(Add, AddAssign, add, add_assign);
impl_binary!(Sub, SubAssign, sub, sub_assign);
impl_binary!(Mul, MulAssign, mul, mul_assign);
impl_binary!(Div, DivAssign, div, div_assign);

impl std::ops::Neg for Tree {
    type Output = Tree;
    fn neg(self) -> Self::Output {
        Tree::op_unary(self, UnaryOpcode::Neg)
    }
}

#[cfg(test)]
mod test {
    use super::*;
    use crate::Context;
    use std::hash::BuildHasher;

    #[test]
    fn tree_x() {
        let x1 = Tree::x();
        let x2 = Tree::x();
        assert!(!x1.ptr_eq(&x2)); // shallow equality
        assert_eq!(x1, x2); // deep equality

        Context::with_ctx(|mut ctx| {
            let x1 = ctx.import(&x1);
            let x2 = ctx.import(&x2);
            assert_eq!(x1, x2);
        });
    }

    #[test]
    fn test_remap_xyz() {
        // Remapping X
        let s = Tree::x() + 1.0;

        let v = s.remap_xyz(Tree::y(), Tree::z(), Tree::x());
        Context::with_ctx(|mut ctx| {
            let v_ = ctx.import(&v);
            assert_eq!(ctx.eval_xyz(v_, 0.0, 1.0, 0.0).unwrap(), 2.0);
        });

        let v = s.remap_xyz(Tree::z(), Tree::x(), Tree::y());
        Context::with_ctx(|mut ctx| {
            let v_ = ctx.import(&v);
            assert_eq!(ctx.eval_xyz(v_, 0.0, 0.0, 1.0).unwrap(), 2.0);
        });

        let v = s.remap_xyz(Tree::x(), Tree::y(), Tree::z());
        Context::with_ctx(|mut ctx| {
            let v_ = ctx.import(&v);
            assert_eq!(ctx.eval_xyz(v_, 1.0, 0.0, 0.0).unwrap(), 2.0);
        });

        // Remapping Y
        let s = Tree::y() + 1.0;

        let v = s.remap_xyz(Tree::y(), Tree::z(), Tree::x());
        Context::with_ctx(|mut ctx| {
            let v_ = ctx.import(&v);
            assert_eq!(ctx.eval_xyz(v_, 0.0, 0.0, 1.0).unwrap(), 2.0);
        });

        let v = s.remap_xyz(Tree::z(), Tree::x(), Tree::y());
        Context::with_ctx(|mut ctx| {
            let v_ = ctx.import(&v);
            assert_eq!(ctx.eval_xyz(v_, 1.0, 0.0, 0.0).unwrap(), 2.0);
        });

        let v = s.remap_xyz(Tree::x(), Tree::y(), Tree::z());
        Context::with_ctx(|mut ctx| {
            let v_ = ctx.import(&v);
            assert_eq!(ctx.eval_xyz(v_, 0.0, 1.0, 0.0).unwrap(), 2.0);
        });

        // Remapping Z
        let s = Tree::z() + 1.0;

        let v = s.remap_xyz(Tree::y(), Tree::z(), Tree::x());
        Context::with_ctx(|mut ctx| {
            let v_ = ctx.import(&v);
            assert_eq!(ctx.eval_xyz(v_, 1.0, 0.0, 0.0).unwrap(), 2.0);
        });

        let v = s.remap_xyz(Tree::z(), Tree::x(), Tree::y());
        Context::with_ctx(|mut ctx| {
            let v_ = ctx.import(&v);
            assert_eq!(ctx.eval_xyz(v_, 0.0, 1.0, 0.0).unwrap(), 2.0);
        });

        let v = s.remap_xyz(Tree::x(), Tree::y(), Tree::z());
        Context::with_ctx(|mut ctx| {
            let v_ = ctx.import(&v);
            assert_eq!(ctx.eval_xyz(v_, 0.0, 0.0, 1.0).unwrap(), 2.0);
        });

        // Test remapping to a constant
        let s = Tree::x() + 1.0;
        let one = Tree::constant(3.0);
        let v = s.remap_xyz(one, Tree::y(), Tree::z());
        Context::with_ctx(|mut ctx| {
            let v_ = ctx.import(&v);
            assert_eq!(ctx.eval_xyz(v_, 0.0, 1.0, 0.0).unwrap(), 4.0);
        });
    }

    #[test]
    fn test_remap_affine() {
        let s = Tree::x();
        // Two rotations by 45° -> 90°
        let t = nalgebra::convert(nalgebra::Rotation3::<f32>::from_axis_angle(
            &nalgebra::Vector3::<f32>::z_axis(),
            -std::f32::consts::FRAC_PI_4,
        ));
        let s = s.remap_affine(t);
        let s = s.remap_affine(t);

        let TreeOp::RemapAffine { target, .. } = &*s else {
            panic!("invalid shape");
        };
        assert!(matches!(&**target, TreeOp::Input(Var::X)));

        Context::with_ctx(|mut ctx| {
            let v_ = ctx.import(&s);

            assert!(
                (ctx.eval_xyz(v_, 0.0, 1.0, 0.0).unwrap() - 1.0).abs() < 1e-6
            );
            assert!(
                (ctx.eval_xyz(v_, 0.0, -2.0, 0.0).unwrap() - -2.0).abs() < 1e-6
            );
        });
    }

    #[test]
    fn test_remap_order() {
        let translate = nalgebra::convert(nalgebra::Translation3::<f32>::new(
            3.0, 0.0, 0.0,
        ));
        let scale =
            nalgebra::convert(nalgebra::Scale3::<f32>::new(0.5, 0.5, 0.5));

        let s = Tree::x();
        let s = s.remap_affine(translate);
        let s = s.remap_affine(scale);

        // Confirm that we didn't stack up RemapAffine nodes
        let TreeOp::RemapAffine { target, .. } = &*s else {
            panic!("invalid shape");
        };
        assert!(matches!(&**target, TreeOp::Input(Var::X)));

        // Basic evaluation testing
        Context::with_ctx(|mut ctx| {
            let v_ = ctx.import(&s);
            assert_eq!(ctx.eval_xyz(v_, 1.0, 0.0, 0.0).unwrap(), 3.5);
            assert_eq!(ctx.eval_xyz(v_, 2.0, 0.0, 0.0).unwrap(), 4.0);
        });

        // Do the same thing but testing collapsing in `Context::import`
        let manual = TreeOp::RemapAffine {
            target: Arc::new(TreeOp::RemapAffine {
                target: TreeOp::Input(Var::X).into(),
                mat: scale,
            }),
            mat: translate,
        }
        .into();
        Context::with_ctx(|mut ctx| {
            let v_ = ctx.import(&manual);
            assert_eq!(ctx.eval_xyz(v_, 1.0, 0.0, 0.0).unwrap(), 3.5);
            assert_eq!(ctx.eval_xyz(v_, 2.0, 0.0, 0.0).unwrap(), 4.0);
        });

        // Swap the order and make sure it still works
        let s = Tree::x();
        let s = s.remap_affine(scale);
        let s = s.remap_affine(translate);

        Context::with_ctx(|mut ctx| {
            let v_ = ctx.import(&s);
            assert_eq!(ctx.eval_xyz(v_, 1.0, 0.0, 0.0).unwrap(), 2.0);
            assert_eq!(ctx.eval_xyz(v_, 2.0, 0.0, 0.0).unwrap(), 2.5);
        });
    }

    #[test]
    fn deep_recursion_drop() {
        let mut x = Tree::x();
        for _ in 0..1_000_000 {
            x += 1.0;
        }
        drop(x);
        // we should not panic here!
    }

    #[test]
    fn deep_recursion_eq() {
        let mut x1 = Tree::x();
        for _ in 0..1_000_000 {
            x1 += 1.0;
        }
        let mut x2 = Tree::x();
        for _ in 0..1_000_000 {
            x2 += 1.0;
        }
        let mut x3 = Tree::x();
        for _ in 0..1_000_000 {
            x3 += 1.0;
        }
        assert_eq!(x1, x2);

        let a = x1.clone() + x1.clone();
        let b = x2.clone() + x2.clone();
        let c = x1.clone() + x2.clone();
        assert_eq!(a, b);
        assert_eq!(b, c);
        assert_eq!(a, c);

        // We expect to cache the `x1 == x2` result, so `e == d` should be as
        // fast as `x1 == x2` (roughly), but `e == f` should be slower.
        let e = x1.clone() + x1.clone();
        let d = x2.clone() + x2.clone();
        let f = x2.clone() + x3.clone();

        let t = std::time::Instant::now();
        assert_eq!(x1, x2);
        let t1 = t.elapsed();

        let t = std::time::Instant::now();
        assert_eq!(e, d);
        let t2 = t.elapsed();

        let t = std::time::Instant::now();
        assert_eq!(e, f);
        let t3 = t.elapsed();

        assert!(t1 * 3 < t3 * 2, "expected {t1:?} to be faster than {t3:?}");
        assert!(t2 * 3 < t3 * 2, "expected {t2:?} to be faster than {t3:?}");
    }

    #[test]
    fn deep_recursion_hash() {
        let mut x1 = Tree::x();
        for _ in 0..1_000_000 {
            x1 += 1.0;
        }
        let mut x2 = Tree::x();
        for _ in 0..1_000_000 {
            x2 += 1.0;
        }
        let state = std::hash::RandomState::new();
        assert_eq!(state.hash_one(&x1), state.hash_one(&x2));

        // `a` and `b` should deduplicate when hashing and therefore be faster
        // than `c`, which mixes `x1` and `x2`
        let a = x1.clone() + x1.clone();
        let b = x2.clone() + x2.clone();
        let c = x1 + x2;

        let t = std::time::Instant::now();
        let ha = state.hash_one(&a);
        let ta = t.elapsed();

        let t = std::time::Instant::now();
        let hb = state.hash_one(&b);
        let tb = t.elapsed();

        let t = std::time::Instant::now();
        let hc = state.hash_one(&c);
        let tc = t.elapsed();

        assert_eq!(ha, hb);
        assert_eq!(hb, hc);
        assert_eq!(ha, hc);

        // Theoretically it should be 2× slower, so we'll assert 1.5×
        assert!(ta * 3 < tc * 2, "expected {ta:?} to be faster than {tc:?}");
        assert!(tb * 3 < tc * 2, "expected {tb:?} to be faster than {tc:?}");
    }

    #[test]
    fn deep_recursion_import() {
        let mut x = Tree::x();
        for _ in 0..1_000_000 {
            x += 1.0;
        }

        let mut tx_total = 0;
        let mut ty_total = 0;

        // CI is less predictable, so average over a larger count
        let n = if std::env::var("CI").is_ok() { 20 } else { 5 };
        for _ in 0..n {
            let tx = Context::with_ctx(|mut ctx| {
                let t = std::time::Instant::now();
                ctx.import(&x); // we should not panic here!
                t.elapsed()
            });

            // `y` should be deduplicated while importing, and therefore should take
            // about the same time as importing `x`.
            let y = x.clone() + x.clone();
            let ty = Context::with_ctx(|mut ctx| {
                let t = std::time::Instant::now();
                ctx.import(&y);
                t.elapsed()
            });

            let tx_millis = tx.as_millis();
            let ty_millis = ty.as_millis();
            tx_total += tx_millis;
            ty_total += ty_millis;
        }
        let err_frac =
            tx_total.abs_diff(ty_total) as f64 / tx_total.min(ty_total) as f64;
        assert!(
            err_frac < 0.1,
            "too much time difference between {:?} ms and {:?} ms",
            tx_total / n,
            ty_total / n,
        );
    }

    #[test]
    fn tree_remap_multi() {
        Context::with_ctx(|mut ctx| {
            let out = Tree::x() + Tree::y() + Tree::z();
            let out = out.remap_xyz(
                Tree::x() * 2.0,
                Tree::y() * 3.0,
                Tree::z() * 5.0,
            );

            let v_ = ctx.import(&out);
            assert_eq!(ctx.eval_xyz(v_, 1.0, 1.0, 1.0).unwrap(), 10.0);
            assert_eq!(ctx.eval_xyz(v_, 2.0, 1.0, 1.0).unwrap(), 12.0);
            assert_eq!(ctx.eval_xyz(v_, 2.0, 2.0, 1.0).unwrap(), 15.0);
            assert_eq!(ctx.eval_xyz(v_, 2.0, 2.0, 2.0).unwrap(), 20.0);

            let out = out.remap_xyz(Tree::y(), Tree::z(), Tree::x());
            let v_ = ctx.import(&out);
            assert_eq!(ctx.eval_xyz(v_, 1.0, 1.0, 1.0).unwrap(), 10.0);
            assert_eq!(ctx.eval_xyz(v_, 2.0, 1.0, 1.0).unwrap(), 15.0);
            assert_eq!(ctx.eval_xyz(v_, 2.0, 2.0, 1.0).unwrap(), 17.0);
            assert_eq!(ctx.eval_xyz(v_, 2.0, 2.0, 2.0).unwrap(), 20.0);
        });
    }

    #[test]
    fn tree_import_cache() {
        let mut x = Tree::x();
        for _ in 0..100_000 {
            x += 1.0;
        }
        let small = Context::with_ctx(|mut ctx| {
            let start = std::time::Instant::now();
            ctx.import(&x);
            start.elapsed()
        });

        // Build a new tree with 4 copies of the original
        let x = x.clone() * x.clone() * x.clone() * x;
        let large = Context::with_ctx(|mut ctx| {
            let start = std::time::Instant::now();
            ctx.import(&x);
            start.elapsed()
        });

        assert!(
            large.as_millis() < small.as_millis() * 2,
            "tree import cache failed: {large:?} is much larger than {small:?}"
        );
    }

    #[test]
    fn tree_import_nocache() {
        let mut x = Tree::x();
        for _ in 0..100_000 {
            x += 1.0;
        }
        let small = Context::with_ctx(|mut ctx| {
            let start = std::time::Instant::now();
            ctx.import(&x);
            start.elapsed()
        });

        // Build a new tree with 4 remapped versions of the original
        let x = x.remap_xyz(Tree::y(), Tree::z(), Tree::x())
            * x.remap_xyz(Tree::z(), Tree::x(), Tree::y())
            * x.remap_xyz(Tree::y(), Tree::x(), Tree::z())
            * x;
        let large = Context::with_ctx(|mut ctx| {
            let start = std::time::Instant::now();
            ctx.import(&x);
            start.elapsed()
        });

        assert!(
            large.as_millis() > small.as_millis() * 2,
            "tree import cache failed:
             {large:?} is not much larger than {small:?}"
        );
    }

    #[test]
    fn tree_from_int() {
        let a = Tree::from(3);
        let b = a * 5;

        Context::with_ctx(|mut ctx| {
            let root = ctx.import(&b);
            assert_eq!(ctx.get_const(root).unwrap(), 15.0);
        });
    }

    #[test]
    fn tree_deriv() {
        // dx/dx = 1
        let x = Tree::x();
        let vx = x.var().unwrap();
        let d = x.deriv(vx);
        let TreeOp::Const(v) = *d else {
            panic!("invalid deriv {d:?}")
        };
        assert_eq!(v, 1.0);

        // dx/dv = 0
        let d = x.deriv(Var::new());
        let TreeOp::Const(v) = *d else {
            panic!("invalid deriv {d:?}")
        };
        assert_eq!(v, 0.0);
    }

    #[test]
    fn tree_pow() {
        let a = Tree::from(3);
        let b = a.pow(3);
        let c = a.pow(-3);
        let d = a.pow(0);

        Context::with_ctx(|mut ctx| {
            let root = ctx.import(&b);
            assert_eq!(ctx.get_const(root).unwrap(), 27.0);
        });
        Context::with_ctx(|mut ctx| {
            let root = ctx.import(&c);
            assert_eq!(ctx.get_const(root).unwrap(), (1f32 / 3.0).powi(3));
        });
        Context::with_ctx(|mut ctx| {
            let root = ctx.import(&d);
            assert_eq!(ctx.get_const(root).unwrap(), 1.0);
        });
    }

    #[test]
    fn tree_poke() {
        #[derive(facet::Facet)]
        struct Transform {
            tree: Tree,
            x: f32,
        }

        let builder = facet::Partial::alloc::<Transform>()
            .unwrap()
            .set_field("tree", Tree::x() + 2.0 * Tree::y())
            .unwrap()
            .set_field("x", 1.0f32)
            .unwrap();
        let t: Transform = builder.build().unwrap().materialize().unwrap();
        assert_eq!(t.x, 1.0);
        Context::with_ctx(|mut ctx| {
            let node = ctx.import(&t.tree);
            assert_eq!(ctx.eval_xyz(node, 1.0, 2.0, 3.0).unwrap(), 5.0);
        });
    }

    #[test]
    fn tree_eq_simple() {
        let a = Tree::from(1.0) + Tree::x();
        let a_ = a.clone();
        let b = Tree::from(1.0) + Tree::x();
        assert_eq!(a_, a);
        assert_eq!(a, b);

        let c = Tree::from(1.0) + Tree::y();
        assert_ne!(a, c);
        assert_ne!(b, c);

        let a = Tree::x().cos();
        let a_ = Tree::x().cos();
        let b = Tree::x().sin();
        assert_eq!(a, a_);
        assert_ne!(a, b);
    }

    #[test]
    fn tree_hash_simple() {
        let a = Tree::from(1.0) + Tree::x();
        let a_ = a.clone();
        let b = Tree::from(1.0) + Tree::x();
        let state = std::hash::RandomState::new();

        assert_eq!(state.hash_one(&a), state.hash_one(&b));
        assert_eq!(state.hash_one(&a), state.hash_one(&a_));

        let c = Tree::from(1.0) + Tree::y();
        assert_ne!(state.hash_one(&a), state.hash_one(&c));

        let d = Tree::from(1.0) * Tree::x();
        assert_ne!(state.hash_one(&a), state.hash_one(&d));

        let a = Tree::x().cos();
        let a_ = Tree::x().cos();
        let b = Tree::x().sin();
        assert_eq!(state.hash_one(&a), state.hash_one(&a_));
        assert_ne!(state.hash_one(&a), state.hash_one(&b));
    }

    #[test]
    fn tree_eq_affine() {
        let x = Tree::from(1.0) + Tree::x();
        let m = nalgebra::convert(nalgebra::Translation3::new(1.0, 2.0, 3.0));
        let t = x.remap_affine(m);
        let a = t.clone() + t.clone();
        let b = x.remap_affine(m) + x.remap_affine(m);

        assert_eq!(a, b);
    }

    #[test]
    fn tree_hash_affine() {
        let x = Tree::from(1.0) + Tree::x();
        let m = nalgebra::convert(nalgebra::Translation3::new(1.0, 2.0, 3.0));
        let t = x.remap_affine(m);
        let a = t.clone() + t.clone();
        let b = x.remap_affine(m) + x.remap_affine(m);

        let state = std::hash::RandomState::new();
        assert_eq!(state.hash_one(&a), state.hash_one(&b));
    }

    #[test]
    fn tree_eq_nan() {
        let a = Tree::from(f32::NAN);
        let a_ = a.clone();
        let b = Tree::from(f32::NAN);

        assert!(a.ptr_eq(&a_));
        assert_eq!(a, a_);
        assert!(!a.ptr_eq(&b));
        assert_eq!(a, b);

        let affine: nalgebra::Affine3<_> =
            nalgebra::convert(nalgebra::Translation3::new(1.0, 2.0, f32::NAN));
        let a = Tree::x().remap_affine(affine);
        let b = Tree::x().remap_affine(affine);
        assert_eq!(a, b);
    }

    #[test]
    fn tree_hash_nan() {
        let a = Tree::from(f32::NAN);
        let a_ = a.clone();
        let b = Tree::from(f32::NAN);
        let c = Tree::from(1.0);
        let state = std::hash::RandomState::new();

        assert_eq!(state.hash_one(&a), state.hash_one(a_));
        assert_eq!(state.hash_one(&a), state.hash_one(&b));
        assert_ne!(state.hash_one(&a), state.hash_one(&c));

        let affine: nalgebra::Affine3<_> =
            nalgebra::convert(nalgebra::Translation3::new(1.0, 2.0, f32::NAN));
        let a = Tree::x().remap_affine(affine);
        let b = Tree::x().remap_affine(affine);
        assert_eq!(state.hash_one(&a), state.hash_one(&b));

        let affine: nalgebra::Affine3<_> =
            nalgebra::convert(nalgebra::Translation3::new(1.0, 2.0, 3.0));
        let c = Tree::x().remap_affine(affine);
        assert_ne!(state.hash_one(&a), state.hash_one(&c));
    }
}
