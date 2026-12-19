//! Test suite for single-point tracing evaluation
//!
//! If the `eval-tests` feature is set, then this exposes a standard test suite
//! for point evaluators; otherwise, the module has no public exports.
use super::{
    CanonicalBinaryOp, CanonicalUnaryOp, bind_xy, bind_xyz, build_stress_fn,
    is_constant_folded, test_args,
};
use crate::{
    context::Tree,
    eval::{Function, MathFunction, Tape, TracingEvaluator},
    shape::{EzShape, Shape, ShapeVars},
    types::FloatExt,
    var::Var,
    vm::Choice,
};

/// Helper struct to put constrains on our `Shape` object
pub struct TestPoint<F>(std::marker::PhantomData<*const F>);
impl<F> TestPoint<F>
where
    F: Function + MathFunction,
    <F as Function>::Trace: AsRef<[Choice]>,
    <F as Function>::Trace: From<Vec<Choice>>,
{
    pub fn test_constant() {
        let p = Tree::constant(1.5);
        let shape = F::from_tree(&p);
        let tape = shape.point_tape(Default::default());
        let mut eval = F::new_point_eval();
        assert_eq!(eval.eval(&tape, &[]).unwrap().0[0], 1.5);
    }

    pub fn test_constant_push() {
        let min = Tree::constant(1.5).min(Var::X);
        let shape = F::from_tree(&min);
        let tape = shape.point_tape(Default::default());
        let mut eval = F::new_point_eval();
        let (r, trace) = eval.eval(&tape, &[2.0]).unwrap();
        assert_eq!(r[0], 1.5);

        let next = shape
            .simplify(
                trace.unwrap(),
                Default::default(),
                &mut Default::default(),
            )
            .unwrap();
        assert_eq!(next.size(), 2); // constant, output

        let tape = next.point_tape(Default::default());
        assert_eq!(eval.eval(&tape, &[2.0]).unwrap().0[0], 1.5);
        assert_eq!(eval.eval(&tape, &[1.0]).unwrap().0[0], 1.5);
        assert!(eval.eval(&tape, &[]).is_err());
    }

    pub fn test_circle() {
        let circle = (Tree::x().square() + Tree::y().square()).sqrt() - 1.0;
        let shape = F::from_tree(&circle);
        let tape = shape.point_tape(Default::default());
        let mut eval = F::new_point_eval();
        assert_eq!(eval.eval(&tape, &[0.0, 0.0]).unwrap().0[0], -1.0);
        assert_eq!(eval.eval(&tape, &[1.0, 0.0]).unwrap().0[0], 0.0);
    }

    pub fn test_p_min() {
        let min = Tree::x().min(Tree::y());
        let shape = F::from_tree(&min);
        let tape = shape.point_tape(Default::default());
        let vs = bind_xy(&tape);
        let mut eval = F::new_point_eval();

        let (r, trace) = eval.eval(&tape, &vs(0.0, 0.0)).unwrap();
        assert_eq!(r[0], 0.0);
        assert!(trace.is_none());

        let (r, trace) = eval.eval(&tape, &vs(0.0, 1.0)).unwrap();
        assert_eq!(r[0], 0.0);
        assert_eq!(trace.unwrap().as_ref(), &[Choice::Left]);

        let (r, trace) = eval.eval(&tape, &vs(2.0, 0.0)).unwrap();
        assert_eq!(r[0], 0.0);
        assert_eq!(trace.unwrap().as_ref(), &[Choice::Right]);

        let (r, trace) = eval.eval(&tape, &vs(f32::NAN, 0.0)).unwrap();
        assert!(r[0].is_nan());
        assert!(trace.is_none());

        let (r, trace) = eval.eval(&tape, &vs(0.0, f32::NAN)).unwrap();
        assert!(r[0].is_nan());
        assert!(trace.is_none());
    }

    pub fn test_p_max() {
        let max = Tree::x().max(Tree::y());
        let shape = F::from_tree(&max);
        let tape = shape.point_tape(Default::default());
        let vs = bind_xy(&tape);
        let mut eval = F::new_point_eval();

        let (r, trace) = eval.eval(&tape, &vs(0.0, 0.0)).unwrap();
        assert_eq!(r[0], 0.0);
        assert!(trace.is_none());

        let (r, trace) = eval.eval(&tape, &vs(0.0, 1.0)).unwrap();
        assert_eq!(r[0], 1.0);
        assert_eq!(trace.unwrap().as_ref(), &[Choice::Right]);

        let (r, trace) = eval.eval(&tape, &vs(2.0, 0.0)).unwrap();
        assert_eq!(r[0], 2.0);
        assert_eq!(trace.unwrap().as_ref(), &[Choice::Left]);

        let (r, trace) = eval.eval(&tape, &vs(f32::NAN, 0.0)).unwrap();
        assert!(r[0].is_nan());
        assert!(trace.is_none());

        let (r, trace) = eval.eval(&tape, &vs(0.0, f32::NAN)).unwrap();
        assert!(r[0].is_nan());
        assert!(trace.is_none());
    }

    pub fn test_p_and() {
        let v = Tree::x().and(Tree::y());
        let shape = F::from_tree(&v);
        let tape = shape.point_tape(Default::default());
        let vs = bind_xy(&tape);
        let mut eval = F::new_point_eval();

        let (r, trace) = eval.eval(&tape, &vs(0.0, 0.0)).unwrap();
        assert_eq!(r[0], 0.0);
        assert_eq!(trace.unwrap().as_ref(), &[Choice::Left]);

        let (r, trace) = eval.eval(&tape, &vs(0.0, 1.0)).unwrap();
        assert_eq!(r[0], 0.0);
        assert_eq!(trace.unwrap().as_ref(), &[Choice::Left]);

        let (r, trace) = eval.eval(&tape, &vs(0.0, f32::NAN)).unwrap();
        assert_eq!(r[0], 0.0);
        assert_eq!(trace.unwrap().as_ref(), &[Choice::Left]);

        let (r, trace) = eval.eval(&tape, &vs(0.1, 1.0)).unwrap();
        assert_eq!(r[0], 1.0);
        assert_eq!(trace.unwrap().as_ref(), &[Choice::Right]);

        let (r, trace) = eval.eval(&tape, &vs(0.1, 0.0)).unwrap();
        assert_eq!(r[0], 0.0);
        assert_eq!(trace.unwrap().as_ref(), &[Choice::Right]);

        let (r, trace) = eval.eval(&tape, &vs(f32::NAN, 1.2)).unwrap();
        assert_eq!(r[0], 1.2);
        assert_eq!(trace.unwrap().as_ref(), &[Choice::Right]);
    }

    pub fn test_p_or() {
        let v = Tree::x().or(Tree::y());
        let shape = F::from_tree(&v);
        let tape = shape.point_tape(Default::default());
        let vs = bind_xy(&tape);

        let mut eval = F::new_point_eval();
        let (r, trace) = eval.eval(&tape, &vs(0.0, 0.0)).unwrap();
        assert_eq!(r[0], 0.0);
        assert_eq!(trace.unwrap().as_ref(), &[Choice::Right]);

        let (r, trace) = eval.eval(&tape, &vs(0.0, 1.0)).unwrap();
        assert_eq!(r[0], 1.0);
        assert_eq!(trace.unwrap().as_ref(), &[Choice::Right]);

        let (r, trace) = eval.eval(&tape, &vs(0.0, f32::NAN)).unwrap();
        assert!(r[0].is_nan());
        assert_eq!(trace.unwrap().as_ref(), &[Choice::Right]);

        let (r, trace) = eval.eval(&tape, &vs(0.1, 1.0)).unwrap();
        assert_eq!(r[0], 0.1);
        assert_eq!(trace.unwrap().as_ref(), &[Choice::Left]);

        let (r, trace) = eval.eval(&tape, &vs(0.1, 0.0)).unwrap();
        assert_eq!(r[0], 0.1);
        assert_eq!(trace.unwrap().as_ref(), &[Choice::Left]);

        let (r, trace) = eval.eval(&tape, &vs(f32::NAN, 1.2)).unwrap();
        assert!(r[0].is_nan());
        assert_eq!(trace.unwrap().as_ref(), &[Choice::Left]);
    }

    pub fn test_p_sin() {
        let s = Tree::x().sin();

        let shape = F::from_tree(&s);
        let tape = shape.point_tape(Default::default());
        let mut eval = F::new_point_eval();

        for x in [0.0, 1.0, 2.0] {
            let (r, trace) = eval.eval(&tape, &[x]).unwrap();
            assert_eq!(r[0], x.sin());
            assert!(trace.is_none());

            let (r, trace) = eval.eval(&tape, &[x]).unwrap();
            assert_eq!(r[0], x.sin());
            assert!(trace.is_none());

            let (r, trace) = eval.eval(&tape, &[x]).unwrap();
            assert_eq!(r[0], x.sin());
            assert!(trace.is_none());
        }

        let s = s + Tree::y();
        let shape = F::from_tree(&s);
        let tape = shape.point_tape(Default::default());
        let vs = bind_xy(&tape);

        for (x, y) in [(0.0f32, 1.0f32), (1.0, 3.0), (2.0, 8.0)] {
            let (r, trace) = eval.eval(&tape, &vs(x, y)).unwrap();
            assert_eq!(r[0], x.sin() + y);
            assert!(trace.is_none());
        }
    }

    pub fn basic_interpreter() {
        let min = (Tree::x() + 1.0).min(Tree::y());
        let shape = F::from_tree(&min);
        let tape = shape.point_tape(Default::default());
        let vs = bind_xy(&tape);
        let mut eval = F::new_point_eval();
        assert_eq!(eval.eval(&tape, &vs(1.0f32, 2.0)).unwrap().0, [2.0]);
        assert_eq!(eval.eval(&tape, &vs(1.0f32, 3.0)).unwrap().0, [2.0]);
        assert_eq!(eval.eval(&tape, &vs(3.0f32, 3.5)).unwrap().0, [3.5]);
    }

    pub fn test_push() {
        let min = Tree::x().min(Tree::y());
        let shape = F::from_tree(&min);
        let tape = shape.point_tape(Default::default());
        let vs = bind_xy(&tape);
        let mut eval = F::new_point_eval();
        assert_eq!(eval.eval(&tape, &vs(1.0f32, 2.0)).unwrap().0, [1.0]);
        assert_eq!(eval.eval(&tape, &vs(3.0f32, 2.0)).unwrap().0, [2.0]);

        let next = shape
            .simplify(
                &vec![Choice::Left].into(),
                Default::default(),
                &mut Default::default(),
            )
            .unwrap();
        let tape = next.point_tape(Default::default());
        let vs = bind_xy(&tape);
        assert_eq!(eval.eval(&tape, &vs(1.0f32, 2.0)).unwrap().0, [1.0]);
        assert_eq!(eval.eval(&tape, &vs(3.0f32, 2.0)).unwrap().0, [3.0]);

        let next = shape
            .simplify(
                &vec![Choice::Right].into(),
                Default::default(),
                &mut Default::default(),
            )
            .unwrap();
        let tape = next.point_tape(Default::default());
        let vs = bind_xy(&tape);
        assert_eq!(eval.eval(&tape, &vs(1.0f32, 2.0)).unwrap().0, [2.0]);
        assert_eq!(eval.eval(&tape, &vs(3.0f32, 2.0)).unwrap().0, [2.0]);

        let min = Tree::x().min(1.0);
        let shape = F::from_tree(&min);
        let tape = shape.point_tape(Default::default());
        let mut eval = F::new_point_eval();
        assert_eq!(eval.eval(&tape, &[0.5]).unwrap().0, [0.5]);
        assert_eq!(eval.eval(&tape, &[3.0]).unwrap().0, [1.0]);

        let next = shape
            .simplify(
                &vec![Choice::Left].into(),
                Default::default(),
                &mut Default::default(),
            )
            .unwrap();
        let tape = next.point_tape(Default::default());
        assert_eq!(eval.eval(&tape, &[0.5]).unwrap().0, [0.5]);
        assert_eq!(eval.eval(&tape, &[3.0]).unwrap().0, [3.0]);

        let next = shape
            .simplify(
                &vec![Choice::Right].into(),
                Default::default(),
                &mut Default::default(),
            )
            .unwrap();
        let tape = next.point_tape(Default::default());
        assert_eq!(eval.eval(&tape, &[0.5]).unwrap().0, [1.0]);
        assert_eq!(eval.eval(&tape, &[3.0]).unwrap().0, [1.0]);
    }

    pub fn test_basic() {
        let (x, y, _) = Tree::axes();

        let shape = F::from_tree(&x);
        let tape = shape.point_tape(Default::default());
        let mut eval = F::new_point_eval();
        assert_eq!(eval.eval(&tape, &[1.0]).unwrap().0, [1.0]);
        assert_eq!(eval.eval(&tape, &[3.0]).unwrap().0, [3.0]);

        let shape = F::from_tree(&y);
        let tape = shape.point_tape(Default::default());
        let mut eval = F::new_point_eval();
        assert_eq!(eval.eval(&tape, &[2.0]).unwrap().0, [2.0]);
        assert_eq!(eval.eval(&tape, &[4.0]).unwrap().0, [4.0]);

        let sum = x + y * 2.5;
        let shape = F::from_tree(&sum);
        let tape = shape.point_tape(Default::default());
        let vs = bind_xy(&tape);
        let mut eval = F::new_point_eval();
        assert_eq!(eval.eval(&tape, &vs(1.0f32, 2.0f32)).unwrap().0, [6.0]);
    }

    pub fn test_p_shape_var() {
        let v = Var::new();
        let a = Tree::x() + Tree::y() + v;
        let s = Shape::<F>::from_tree(&a);

        let mut eval = Shape::<F>::new_point_eval();
        let tape = s.ez_point_tape();
        assert!(eval.eval(&tape, 1.0f32, 2.0, 0.0).is_err());

        let mut h = ShapeVars::new();
        assert!(eval.eval(&tape, 1.0f32, 2.0, 0.0).is_err());
        assert!(eval.eval_with_vars(&tape, 1.0f32, 2.0, 0.0, &h).is_err());

        let index = v.index().unwrap();
        h.insert(index, 3.0f32);
        assert_eq!(
            eval.eval_with_vars(&tape, 1.0f32, 2.0, 0.0, &h).unwrap().0,
            6.0
        );
        h.insert(index, 4.0f32);
        assert_eq!(
            eval.eval_with_vars(&tape, 1.0f32, 2.0, 0.0, &h).unwrap().0,
            7.0
        );
    }

    pub fn test_p_stress_n(depth: usize) {
        let node = build_stress_fn(depth);

        // Pick an input slice that's guaranteed to be > 1 SIMD register
        let args = (0..32).map(|i| i as f32 / 32f32).collect::<Vec<f32>>();
        let x: Vec<_> = args.clone();
        let y: Vec<_> = x[1..].iter().chain(&x[0..1]).cloned().collect();
        let z: Vec<_> = x[2..].iter().chain(&x[0..2]).cloned().collect();

        let shape = F::from_tree(&node);
        let mut eval = F::new_point_eval();
        let tape = shape.point_tape(Default::default());
        let vs = bind_xyz(&tape);

        let mut out = vec![];
        for i in 0..args.len() {
            out.push(eval.eval(&tape, &vs(x[i], y[i], z[i])).unwrap().0[0]);
        }

        for (i, v) in out.iter().cloned().enumerate() {
            let q = node.eval_xyz(x[i], y[i], z[i]).unwrap();
            let err = (v - q).abs();
            assert!(
                err < 1e-2, // generous error bounds, for the 512-op case
                "mismatch at index {i} ({}, {}, {}): {v} != {q} [{err}], {}",
                x[i],
                y[i],
                z[i],
                depth,
            );
        }

        // Compare against the VmShape evaluator as a baseline.  It's possible
        // that S is also a VmShape, but this comparison isn't particularly
        // expensive, so we'll do it regardless.
        use crate::vm::VmShape;
        let shape = VmShape::from_tree(&node);
        let mut eval = VmShape::new_point_eval();
        let tape = shape.ez_point_tape();

        let mut cmp = vec![];
        for i in 0..args.len() {
            cmp.push(eval.eval(&tape, x[i], y[i], z[i]).unwrap().0);
        }

        for (a, b) in out.iter().zip(cmp.iter()) {
            assert!((a - b).abs() < 1e-6);
        }
    }

    pub fn test_p_stress() {
        for n in [4, 8, 12, 16, 32] {
            Self::test_p_stress_n(n);
        }
    }

    pub fn test_p_rand() {
        let b = Tree::x().rand();
        let shape = F::from_tree(&b);
        let mut eval = F::new_point_eval();
        let tape = shape.point_tape(Default::default());

        assert_eq!(eval.eval(&tape, &[1.0]).unwrap().0[0], 1.0.rand());
        assert_eq!(eval.eval(&tape, &[2.0]).unwrap().0[0], 2.0.rand());
    }

    pub fn test_p_mix() {
        let mix = Tree::x().mix(Tree::y());
        let shape = F::from_tree(&mix);
        let mut eval = F::new_point_eval();
        let tape = shape.point_tape(Default::default());

        assert_eq!(
            eval.eval(&tape, [0.0, 1.0].as_slice()).unwrap().0[0],
            1.0.mix(0.0)
        );
        assert_eq!(
            eval.eval(&tape, [2.0, 3.0].as_slice()).unwrap().0[0],
            3.0.mix(2.0)
        );
        assert_eq!(
            eval.eval(&tape, [f32::NAN, 3.0].as_slice()).unwrap().0[0],
            3.0.mix(f32::NAN)
        );
        assert_eq!(
            eval.eval(&tape, [3.0, f32::NAN].as_slice()).unwrap().0[0],
            f32::NAN.mix(3.0)
        );

        // Test mix(reg, imm) and mix(imm, reg)
        let mix = Tree::x().mix(5.0);
        let shape = F::from_tree(&mix);
        let mut eval = F::new_point_eval();
        let tape = shape.point_tape(Default::default());
        assert_eq!(
            eval.eval(&tape, [0.0].as_slice()).unwrap().0[0],
            0.0.mix(5.0)
        );
        assert_eq!(
            eval.eval(&tape, [2.0].as_slice()).unwrap().0[0],
            2.0.mix(5.0)
        );

        let mix = Tree::constant(5.0).mix(Tree::x());
        let shape = F::from_tree(&mix);
        let mut eval = F::new_point_eval();
        let tape = shape.point_tape(Default::default());
        assert_eq!(
            eval.eval(&tape, [0.0].as_slice()).unwrap().0[0],
            5.0.mix(0.0)
        );
        assert_eq!(
            eval.eval(&tape, [2.0].as_slice()).unwrap().0[0],
            5.0.mix(2.0)
        );
        assert_eq!(
            eval.eval(&tape, [f32::NAN].as_slice()).unwrap().0[0],
            5.0.mix(f32::NAN)
        );

        // Test mix(reg, imm) and mix(imm, reg) with NAN
        let mix = Tree::x().mix(f32::NAN);
        let shape = F::from_tree(&mix);
        let mut eval = F::new_point_eval();
        let tape = shape.point_tape(Default::default());
        assert_eq!(
            eval.eval(&tape, [0.0].as_slice()).unwrap().0[0],
            0.0.mix(f32::NAN)
        );
        assert_eq!(
            eval.eval(&tape, [2.0].as_slice()).unwrap().0[0],
            2.0.mix(f32::NAN)
        );

        let mix = Tree::constant(f32::NAN).mix(Tree::x());
        let shape = F::from_tree(&mix);
        let mut eval = F::new_point_eval();
        let tape = shape.point_tape(Default::default());
        assert_eq!(
            eval.eval(&tape, [0.0].as_slice()).unwrap().0[0],
            f32::NAN.mix(0.0)
        );
        assert_eq!(
            eval.eval(&tape, [2.0].as_slice()).unwrap().0[0],
            f32::NAN.mix(2.0)
        );
        assert_eq!(
            eval.eval(&tape, [f32::NAN].as_slice()).unwrap().0[0],
            f32::NAN.mix(f32::NAN)
        );
    }

    pub fn test_unary<C: CanonicalUnaryOp>() {
        // Pick a bunch of arguments, some of which are spicy
        let args = test_args();

        for v in [Tree::x(), Tree::y(), Tree::z(), Tree::from(Var::new())]
            .into_iter()
        {
            let node = C::build(v);
            let shape = F::from_tree(&node);
            let mut eval = F::new_point_eval();
            let tape = shape.point_tape(Default::default());

            for &a in args.iter() {
                let (o, trace) = eval.eval(&tape, &[a]).unwrap();
                assert!(trace.is_none());
                let v = C::eval_f32(a);
                let o = o[0];
                assert!(
                    (o == v) || (v.is_nan() && o.is_nan()),
                    "mismatch in '{}' at {a}: {v} != {o} ({})",
                    C::NAME,
                    o - v
                )
            }
        }
    }

    fn compare_point_results<C: CanonicalBinaryOp>(
        lhs: f32,
        rhs: f32,
        out: f32,
        constant_folded: bool,
        name: &str,
    ) {
        let value = C::eval(lhs, rhs);
        assert!(
            (out == value)
                || value.is_nan() && out.is_nan()
                || value.is_nan() && constant_folded,
            "mismatch in '{name}' at ({lhs}, {rhs}): {value} != {out} ({})",
            out - value
        )
    }

    pub fn test_binary_reg_reg<C: CanonicalBinaryOp>() {
        let args = test_args();

        let va = Var::new();
        let vb = Var::new();

        let name = format!("{}(reg, reg)", C::NAME);
        for &lhs in args.iter() {
            for &rhs in args.iter() {
                let node = C::build(va, vb);
                let constant_folded = is_constant_folded(&node);

                let shape = F::from_tree(&node);
                let mut eval = F::new_point_eval();
                let tape = shape.point_tape(Default::default());
                let vars = tape.vars();

                let i_index = vars[&va];
                let j_index = vars[&vb];
                assert_ne!(i_index, j_index);

                let mut args = [0.0; 2];
                args[j_index] = rhs;
                args[i_index] = lhs;

                let (out, _trace) = eval.eval(&tape, &args).unwrap();

                Self::compare_point_results::<C>(
                    lhs,
                    rhs,
                    out[0],
                    constant_folded,
                    &name,
                );
            }
        }

        for &lhs in args.iter() {
            let node = C::build(va, va);
            let constant_folded = is_constant_folded(&node);

            let shape = F::from_tree(&node);
            let mut eval = F::new_point_eval();
            let tape = shape.point_tape(Default::default());
            let vars = tape.vars();

            let i_index = vars[&va];
            assert_eq!(i_index, 0);

            let args = [lhs];
            let (out, _trace) = eval.eval(&tape, &args).unwrap();

            Self::compare_point_results::<C>(
                lhs,
                lhs,
                out[0],
                constant_folded,
                &name,
            );
        }
    }

    pub fn test_binary_reg_imm<C: CanonicalBinaryOp>() {
        let args = test_args();

        let va = Var::new();

        let name = format!("{}(reg, imm)", C::NAME);
        for &lhs in args.iter() {
            for &rhs in args.iter() {
                let node = C::build(va, rhs);
                let constant_folded = is_constant_folded(&node);

                let shape = F::from_tree(&node);
                let mut eval = F::new_point_eval();
                let tape = shape.point_tape(Default::default());

                let (out, _trace) = eval.eval(&tape, &[lhs]).unwrap();

                Self::compare_point_results::<C>(
                    lhs,
                    rhs,
                    out[0],
                    constant_folded,
                    &name,
                );
            }
        }
    }

    pub fn test_binary_imm_reg<C: CanonicalBinaryOp>() {
        let args = test_args();

        let va = Var::new();

        let name = format!("{}(imm, reg)", C::NAME);
        for &lhs in args.iter() {
            for &rhs in args.iter() {
                let node = C::build(lhs, va);
                let constant_folded = is_constant_folded(&node);

                let shape = F::from_tree(&node);
                let mut eval = F::new_point_eval();
                let tape = shape.point_tape(Default::default());

                let (out, _trace) = eval.eval(&tape, &[rhs]).unwrap();

                Self::compare_point_results::<C>(
                    lhs,
                    rhs,
                    out[0],
                    constant_folded,
                    &name,
                );
            }
        }
    }

    pub fn test_binary<C: CanonicalBinaryOp>() {
        Self::test_binary_reg_reg::<C>();
        Self::test_binary_reg_imm::<C>();
        Self::test_binary_imm_reg::<C>();
    }

    pub fn test_multi_output() {
        let a = Tree::x().min(Tree::y());
        let b = Tree::x().max(Tree::y());

        let shape = F::from_trees(&[a, b]);
        let mut eval = F::new_point_eval();
        let tape = shape.point_tape(Default::default());
        let vs = bind_xy(&tape);

        let (out, _trace) = eval.eval(&tape, &vs(1.0f32, 2.0f32)).unwrap();
        assert_eq!(out[0], 1.0);
        assert_eq!(out[1], 2.0);
    }

    pub fn test_multi_choice() {
        // `min` sorts by index, so the ordering should be deterministic
        let b = Tree::z().min(Tree::x().min(Tree::y()));
        let shape = F::from_tree(&b);
        let mut eval = F::new_point_eval();
        let tape = shape.point_tape(Default::default());
        let vs = bind_xyz(&tape);

        let (out, trace) =
            eval.eval(&tape, &vs(1.0f32, 2.0f32, 3.0f32)).unwrap();
        assert_eq!(out[0], 1.0);
        let trace = trace.expect("should have a trace").as_ref();
        assert_eq!(trace.len(), 2);
        assert_eq!(trace[0], Choice::Left); // pick x in min(x, y)
        assert_eq!(trace[1], Choice::Right); // pick a in min(z, a)

        let (out, trace) =
            eval.eval(&tape, &vs(2.0f32, 1.0f32, 3.0f32)).unwrap();
        assert_eq!(out[0], 1.0);
        let trace = trace.expect("should have a trace").as_ref();
        assert_eq!(trace.len(), 2);
        assert_eq!(trace[0], Choice::Right); // pick y in min(x, y)
        assert_eq!(trace[1], Choice::Right); // pick a in min(z, a)

        let (out, trace) =
            eval.eval(&tape, &vs(2.0f32, 3.0f32, 1.0f32)).unwrap();
        assert_eq!(out[0], 1.0);
        let trace = trace.expect("should have a trace").as_ref();
        assert_eq!(trace.len(), 2);
        assert_eq!(trace[0], Choice::Left); // pick x in min(x, y)
        assert_eq!(trace[1], Choice::Left); // pick z in min(z, a)

        let (out, trace) =
            eval.eval(&tape, &vs(3.0f32, 2.0f32, 1.0f32)).unwrap();
        assert_eq!(out[0], 1.0);
        let trace = trace.expect("should have a trace").as_ref();
        assert_eq!(trace.len(), 2);
        assert_eq!(trace[0], Choice::Right); // pick y in min(x, y)
        assert_eq!(trace[1], Choice::Left); // pick z in min(z, a)
    }
}

#[macro_export]
macro_rules! point_test {
    ($i:ident, $t:ty) => {
        #[test]
        fn $i() {
            $crate::eval::test::point::TestPoint::<$t>::$i()
        }
    };
}

#[macro_export]
macro_rules! point_tests {
    ($t:ty) => {
        $crate::point_test!(test_constant, $t);
        $crate::point_test!(test_constant_push, $t);
        $crate::point_test!(test_circle, $t);
        $crate::point_test!(test_p_max, $t);
        $crate::point_test!(test_p_min, $t);
        $crate::point_test!(test_p_sin, $t);
        $crate::point_test!(test_p_and, $t);
        $crate::point_test!(test_p_or, $t);
        $crate::point_test!(basic_interpreter, $t);
        $crate::point_test!(test_push, $t);
        $crate::point_test!(test_basic, $t);
        $crate::point_test!(test_p_shape_var, $t);
        $crate::point_test!(test_p_stress, $t);
        $crate::point_test!(test_p_mix, $t);
        $crate::point_test!(test_p_rand, $t);
        $crate::point_test!(test_multi_output, $t);
        $crate::point_test!(test_multi_choice, $t);

        mod p_unary {
            use super::*;
            $crate::all_unary_tests!(
                $crate::eval::test::point::TestPoint::<$t>
            );
        }

        mod p_binary {
            use super::*;
            $crate::all_binary_tests!(
                $crate::eval::test::point::TestPoint::<$t>
            );
        }
    };
}
