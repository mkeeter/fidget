use criterion::{BenchmarkId, Criterion, criterion_group, criterion_main};
use fidget_core::{
    context::Tree,
    eval::{Function, MathFunction},
    shape::{EzShape, Shape},
};
use std::hint::black_box;

pub fn run_bench<F: Function + MathFunction>(
    c: &mut Criterion,
    tree: Tree,
    test_name: &'static str,
    name: &'static str,
) {
    let shape_vm = &Shape::<F>::from_tree(&tree);
    let mut eval = Shape::<F>::new_float_slice_eval();
    let tape = shape_vm.ez_float_slice_tape();

    let mut group = c.benchmark_group(test_name);
    for n in [10, 100, 1000] {
        let data = (0..n).map(|i| i as f32 / n as f32).collect::<Vec<f32>>();
        let t = &tape;
        group.bench_function(BenchmarkId::new(name, n), |b| {
            b.iter(|| {
                black_box(eval.eval(t, &data, &data, &data).unwrap());
            })
        });
    }
}

pub fn test_single_fn<F: Function + MathFunction>(
    c: &mut Criterion,
    name: &'static str,
) {
    run_bench::<F>(c, Tree::x().sin(), "single function", name);
}

pub fn test_many_fn<F: Function + MathFunction>(
    c: &mut Criterion,
    name: &'static str,
) {
    let out = Tree::x().sin() + Tree::y().cos() + Tree::z().exp();

    run_bench::<F>(c, out, "many functions", name);
}

pub fn test_single_fns(c: &mut Criterion) {
    test_single_fn::<fidget::vm::VmFunction>(c, "vm");
    #[cfg(feature = "jit")]
    test_single_fn::<fidget::jit::JitFunction>(c, "jit");
}

pub fn test_many_fns(c: &mut Criterion) {
    test_many_fn::<fidget::vm::VmFunction>(c, "vm");
    #[cfg(feature = "jit")]
    test_many_fn::<fidget::jit::JitFunction>(c, "jit");
}

criterion_group!(benches, test_single_fns, test_many_fns);
criterion_main!(benches);
