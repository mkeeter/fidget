# 0.6.1 (unreleased)
- Consolidate interval tile shaders in `fidget-wgpu`, so that we don't compile
  separate pipelines for  64³ → 16³ and 16³ → 4³ stages.  This changes internal
  data layouts (adding a `tile_sizes` member to the tile queue).
- Explicitly left-bias `min` and `max` operations in the `Context`, so that the
  deeper branch is on the left-hand side.  When running in an interpreter that
  does not reallocate registers, this improves the chances of being able to
  fully elide a `min` / `max` operation during simplification, versus needing to
  insert a "copy" instruction.  This fixes a minor performance regression in the
  `fidget-cli` implementation of GPU rendering: going from script to tree to
  `Context::import` previously led to right-biased graphs.
- In Fidget bytecode, use byte 2 as the source register for the `OUTPUT` opcode,
  for consistency with other operations.  Previously, we used byte 1, which is
  the output **register**, rather than a source.
- Changed `fidget-wgpu` internals to render directly at the specified image
  size, rather than rounding up to 64x64(x64) tiles.  This should not be
  user-visible, but matters if people are reusing shaders and shader fragments.
- In `fidget-wgpu`, changed 3D image rendering to saturate when voxels are
  touching the camera, to match the CPU renderer. Saturated voxels snap to the
  image's depth (_not_ `depth - 1`) and have a normal of `[0, 0, 1]`.
- Add `fidget::render::ThreadPool::with_thread_count` constructor, which lets
  users avoid an explicit `rayon` dependency
- Add `windows-11-arm` and `ubuntu-26.06-arm` to platforms tested in CI
- Fix an incorrect cache flush when using the JIT on Windows 11 ARM.
- Fix incorrect calculation of `icache_line_size` and `dcache_line_size` on
  Linux ARM targets
- Fix incorrect function calls in ARM JIT's point evaluator

# 0.6.0
In this release, there are two big changes:

- Promoted `Tree`'s to the first-class entry point, demoted `Context`.  This
  will probably break a bunch of stuff, but should be easy to fix (unless you
  are using a single long-lived `Context`, in which case — email me!)
- I rewrote the whole GPU API again!  Sorry!

## Trees are the recommended entry point to the API
For a long time, Fidget has had two kinds of ways to manipulation math
expressions:

- The `Context` type stores deduplicated, optimized expressions with `Node`
  objects as handles.  A `Node` is a wrapper around a `usize` index.  This has
  the downside that a `(Context, Node)` tuple may not be valid: the `Node` could
  be from a different context!  The `BadNode` error variant existed to handle
  these cases.
- A `Tree` is a reference-counted directed acyclic graph of math operations.
  Trees are always valid, because they carry with them all of their children.

In this release, we eliminate `BadNode` errors by branding `Node` handles with a
lifetime, which is strongly tied to their `Context` object.  The downside here
is that `Context` objects can no longer have indefinite lifetimes; they must
only exist within a particular scope.

Here's what that looks like:

```rust
let out = Context::with_ctx(|mut ctx| { // scope to bound the context lifetime
    let x = ctx.x();
    let y = ctx.y();
    let sum = ctx.add(x, y); // no possible BadNode errors here
    // do something with sum, returning a value
});
```

Types built from math graphs (e.g. functions and shapes) now consistently have
`from_context` and `from_tree` functions, versus the previous inconsistent mix
of `new` and `impl From`.  I expect the vast majority of library users to use
`from_tree` everywhere and not need direct access to the `Context` type, but it
remains public Just In Case.

As a very not-recommended backdoor, `Context::new_without_node_safety` will
build a context object without a lifetime brand.  This `Context` can be used
anywhere, and will panic (or return an invalid node) if the caller mixes nodes.

To emphasize this change, we no longer re-export `fidget::context::Context` as
`fidget::Context`.  It's still available under the longer path.

## `fidget-wgpu` changes
The overarching theme here is a single `trait Context` (no relation to the
`fidget::Context`), which is used for all of the different rendering passes
(evaluation, shading, etc).  This trait splits up size-independent configuration
buffers (`Workspace`) with size-dependent image buffers (`Buffers`) and allows
them to be constructed separately.  As always, see the docstrings for more
details.

## Other miscellaneous changes
- Makes `fidget::wgpu::buf::FlexBuffer::new` and `grow_to_fit` public
- Fix a bug in `fidget_jit` on AArch64 where `w28` was corrupted in JIT
  functions which use over 4096 bytes of stack.
- Add bring-your-own-encoder functions to `fidget::wgpu` context objects.  This
  allows us to integrate with other WGPU rendering pipelines which only provide
  a `CommandEncoder`; see the main `fidget_wgpu` module docs for details.
- Add `vars()` to the `Bytecode` object, which stores the shape's `Arc<VarMap>`
- Make `TreeOp::partial_eq` and `TreeOp::hash` memoize shared work.  This may be
  slightly slower for deep trees with no sharing, but is a significant speedup
  for trees with shared branches (to be pedantic, these would be directed
  acyclic graphs, rather than trees).
- Switched `VarMap` to use a `BTreeMap` under the hood (instead of a `HashMap`).
  This allows a `const` constructor, which in turn allows a default-constructed
  empty `&VarMap`.
- Add `Hash` to `RegionSize` (and therefore to `ImageSize` and `VoxelSize`)
- Change `Grad::min` and `max` implementations (along with their JIT
  counterparts) to make different decisions if the two sides are equal.  This
  ensures that (for example) the expression `min(a, b) + max(a, b)` has the
  correct gradient.  Thanks to @LukeP0WERS for the fix!
- Made shader fragments in `fidget_wgpu` public; every module now has a
  `shaders` sub-module which contains `&str` constants for shader fragments.
  This allows other crates to reuse Fidget's shader infrastructure, e.g.
  interval arithmetic or tape evaluation.
- Add `len(Tree)` function to `fidget-rhai` bindings, to get (deduplicated) tree
  size for debugging.
- Fix a significant bug in how simplification traces are populated in the x86
  JIT (only the first item was being changed); thanks to @fpfcmsr for the fix!
- Add `ShapeColor::map` to map a function across all three channels
- Rewrote evaluator tests to use `Tree` instead of `Context`, which is shorter
  and easier to read
- Add `Tree::eval_xyz` and `Tree::if_nonzero_else`, which forward to the
  relevant `Context` functions
- Add `MathFunction::from_tree` and `MathFunction::from_trees` helper functions,
  with a reasonable default implementation
- Add `Tree::from_text` to match `Context::from_text`, and switch to using it in
  many test functions
- `Context::eval_xyz` now uses the `VmShape`'s point evaluator, instead of its
  own implementation
- Remove `VarError` and `ConstError` in favor of returning an `Option<..>`
- Remove `NotAVar` and `TryFrom<Tree> for Var` in favor of the plain `var()`

# 0.5.1
The most significant change in this version is unlocking all-GPU rendering: we
can start with a shape on the CPU, then perform a full rendering pipeline
(including shading and post-processing) entirely on the GPU.  The APIs were
codesigned along with [Halfspace](https://github.com/mkeeter/halfspace),
with a goal of moving its heavy work to the GPU for native-equivalent
performance on the web.

As such, this release includes *many* changes to `fidget::wgpu`, which I break
out into a separate section below.  It also includes a bunch of other changes!

- In `fidget::raster`, reorganize `RenderConfig` to separate out the render
  settings (transform, size, etc) from evaluation settings (thread count,
  cancellation, etc); the latter are now in a new `EvalConfig`.
- Add `z` to `fidget::raster::pixel::RenderConfig` to set the Z evaluation level
- Move `PartialEq` implementation from `Tree` to `TreeOp`; switch to
  `OrderedFloat` semantics so that pointer comparisons are valid.  Previously,
  the `Eq` implementation on `Tree` was invalid (due to non-reflexive `NaN`
  comparisons), but it's now fixed.
- Add a `Hash` implementation to `Tree` and `TreeOp`, again using `OrderedFloat`
  semantics.  This allows trees to be stored in hashmaps; thanks to @virtualritz
  for the suggestion!
- Move more VM functions onto `Grad` and `Interval` (out of the VM
  implementation); add a `FloatExt` trait which adds them to `f32` as well.
- Fix a JIT bug in the gradient evaluator on Windows, where we assumed that
  input `&[Grad]` slices were aligned to 16 bytes.  This caused a Access
  Violation error code when running the JITted function (0xC0000005).
- Add fast path for interval trigonometry functions when `lower == upper`
- Add new `rand` and `mix` opcodes, which can be used for deterministic
  pseudo-random number generation.  There are also examples of single-octave and
  multi-octave Perlin noise in the repository showing how these can be used.
- **Switch to using `f32` everywhere**.  Fidget's evaluators always used `f32`
  internally, but other components (e.g. constants in a `Context`) were `f64`.
  Using `f32` everywhere makes this more consistent, and lets us remove a bunch
  of annoying workarounds (e.g epsilons scattered throughout the evaluator test
  suite).
    - As a side effect, the evaluator test suite now confirms that evaluators
      **agree exactly** with the canonical operator definition.  This required
      removing the JIT implementation for `modulo`, which was not exactly in
      agreement with the non-JIT implementation.

## `fidget::wgpu` changes
This section may not be all-inclusive; sorry!  I _did_ warn you that
`fidget::wgpu` was "even more experimental than the rest of Fidget"!.

- `fidget::wgpu` now uses the `RenderConfig` type from `fidget::raster` instead
  of its own, slightly-different `RenderConfig`.  This was, in fact, the
  motivation for the reorganization!
    - Render size in `fidget::wgpu::voxel` is now set by the `RenderConfig`,
      instead of by the `Buffers` object.  This means that buffers are generated
      without a size, and resized when passed to render functions.  Functions
      which do resizing have a new possible error variant if the render size is
      too large for WGPU buffers.
    - Removed size from many buffer construction functions in
      `fidget::wgpu::voxel`, since they're resized when used in evaluation.
    - Add `fidget::wgpu::buf::DepthImageBuffer`, which is a flexible image
      buffer taking a `VoxelSize` (so that it preserves depth).
- Add `fidget::wgpu::pixel` module for 2D rasterization on the GPU.  This is
  sometimes slower than the CPU evaluator for very complex expressions, but is
  blazingly fast for simpler expressions.  Plus, it allows for an all-GPU
  evaluation architecture when embedding Fidget into other applications.
    - The `fidget::wgpu::pixel::effects` module is also new; it includes merging
      and color evaluation for 2D images.
- Move `fidget_wgpu::effects` to `fidget_wgpu::voxel::effects`
- Add evaluation of per-pixel colors to `fidget_wgpu::voxel::effects`; see
  `fidget_wgpu::voxel::effects::Context::submit_color` as the main entry point.
    - Move `ShapeColorBuffers` construction to top-level `Gpu` object
- `VarMap` now implements `Debug`
- `VarMap::has_free_vars` checks whether there are non-XYZ vars in the map
- `RawDistancePixel` now implements `zerocopy::IntoBytes`
- Restored `RawDistancePixel::distance` to get a distance value; it's now a
  simple `Option<f32>` (not the previous weird `Result<f32, PixelFill>`).
- `submit*` functions in WebGPU voxel rendering no longer take an optional `out`
  parameter; callers should instead use `Gpu::copy` and `Gpu::map` (along with
  `Gpu::read_buffer_for` to generate the host-readable buffer)
- More reorganization of `fidget::wgpu` buffer APIs
- Remove timestamps from `fidget::wgpu` pixel and voxel rendering; they will
  come back in a new form at some point in the future
- Make `RenderShape` _not_ store GPU objects, so it can be constructed
  independently through `RenderShape::new` (and shared between threads).
- Similarly, make `ShapeColorBuffers` not store GPU objects, so it can be
  constructed independently through `ShapeColorBuffers::new` (and shared between
  threads).
- Rename the workspace buffer objects from `Buffers` to `Workspace` (e.g.
  `fidget::wgpu::voxel::Buffers`) to more clearly reflect their usage.
- Bump to `wgpu 30.0.1`

# 0.5.0
This is a large release with a bunch of small features, reorganization, and one
big new crate (`fidget-wgpu`, re-exported as `fidget::wgpu`).  The goal of
`fidget::wgpu` is to perform all pixel-processing operations on the GPU,
including both rasterization (function evaluation) and shading.  Right now, the
crate has building blocks for voxel rendering; pixel rendering is coming in a
subsequent release.  Expect the APIs to change shape as I actually try to use
them in an application.

- Big reorganization of `fidget::raster`
    - `render2d` and `render3d` modules are renamed to `pixel` and `voxel`,
      respectively
    - `ImageRenderConfig` and `VoxelRenderConfig` are both renamed to
      `RenderConfig` (in different namespaces)
    - Similarly, each namespace contains an `Image` and `RenderSize` type
      definition.  `voxel::Image` replaces `GeometryBuffer`; `pixel::Image` is
      equivalent to `fidget::raster::Image<DistancePixel>` in the previous code
      (but see the next point about renaming!)
    - Renamed `DistancePixel` to `RawDistancePixel`; added an unpacked `enum
      DistancePixel` (instead of using `Result<f32, PixelFill>` as a weird
      `Either` type
    - The tile sizes member of `RenderConfig` is now optional and will fall back
      to the evaluator's tile size if not populated
        - This adds a `F: RenderHints` trait bound for many functions in
          `fidget::raster`
- Add `Image::build` function to build an image from a `Vec<T>` and
  `ImageSizeLike`, returning an error if the data size is incorrect.
- Revamping `fidget-bytecode`
    - Reserve register `u8::MAX` to represent an inline immediate
    - Remove separate opcodes, e.g. `SubRegReg`, `SubRegImm`, and `SubImmReg`
      now all generate `BytecodeOp::Sub` (using the reserved register as needed
      for immediates).
    - This also removes the `enum RegOpDiscriminants` from `fidget_core`
    - `reg_count` and `mem_count` are now counts (rather than "highest value")
- Add `PartialEq` for `GeometryPixel`
- Major refactoring of error types
    - `fidget::Error` is removed in favor of fine-grained error types
    - The error type for a function now represents all of the errors that it can
      return (and no others)
    - All errors still implement standard error traits, so application-level
      code using `anyhow` (or similar) may not need to change
- Fix a bug in bulk evaluator argument checks where mismatched slices could be
  allowed under some circumstances
- Add `VmData::asm` to get an immutable reference to the inner `RegTape`
- Add `RegTape::repack_map` and `RegTape::repack` to repack registers by
  frequency (making register 0 the most frequently used, etc)
- Add `RegOp::visit_regs` and `RegOp::visit_regs_mut` to visit registers in an
  operation
- Add `fidget-wgpu` crate
    - This is even more experimental than the rest of Fidget!
    - There are two user-facing modules: `voxel` does voxel rasterization (depth
      and normal), and `effects` does raster effects (e.g. shading)
    - More to come (e.g. RGB evaluation and pixel / 2D rasterization)
- Add `VarMap::iter` to iterate over `(var, index)` tuples
- Simplified `Shape`, which was doing too much
    - It no longer has its own transform matrix; bring your own to the
      evaluation functions (with new `eval_with_transform` flavors)
    - It no longer supports custom axes; it now always uses  `Var::{X, Y, Z}`
    - Other tweaks to shape evaluation functions: `eval_v` is now
      `eval_with_vars`, and there's a separate `eval_with_transform` (along with
      `eval_with_transform_and_vars`).  These all return new error types too!
- Add `output_count()` to `Function` trait
- Add `ShapeVars::check` and `ShapeVars::contains_key` to check whether the
  variable map is sufficient to evaluate a particular shape.
- Change `fidget_raster` and `fidget_mesh` functions to take a `BoundShape<F>`,
  which represents a shape and all of its associated variables.  A `BoundShape`
  may be constructed using `TryFrom` for shapes with no variables other than X,
  Y, Z; otherwise, `Shape::bind` must be used.  This removes a potential
  `unwrap()` during rendering, because evaluation requires all variables to be
  present.
- Rename `trait ImageSizeLike` to `trait RenderSize` in `fidget_raster`; remove
  `width` and `height` from `trait RenderConfig` and add a `RenderConfig:
  RenderSize` bound
- Improve denoising pass: back-facing normals are now removed from candidates
- Switched `GeometryPixel` back to having a `u32` for depth; we are planning to
  move more post-processing to the GPU, so it's helpful to keep pixels lossless
  for as long as possible.
- Add `From<VoxelSize> for ImageSize` (which drops the depth value)
- Add `Image::as_bytes()`, which returns the raw byte array (e.g. for saving to
  a file).
- Add `Image::as_slice()`, which returns the raw pixel array as a slice
- Improve `fidget_raster::effects::compute_ssao`
    - Fix pixel-center position (which caused a subtle bias)
    - Make noise sampling more random, eliminating cyclic patterns that led to
      horizontal striations
    - Correctly handle non-square images (fixing a known deficiency)
    - Use rejection sampling when building kernel and noise arrays to uniformly
      sample on the boundary of a unit sphere / circle (this is probably
      overkill, but can prevent very subtle biases)
    - Transposed `ssao_kernel` and `ssao_noise` matrices so that they can be
      directly uploaded to the GPU as `array<array<f32, 3>>` and `array<vec2f>`
      buffers respectively
- Remove `Default` from `fidget_raster::{voxel, pixel}::RenderConfig`, because
  baking in a size is a questionable API choice.  Added
  `RenderConfig::from_size` as a replacement, which can similarly be used as a
  base for constructing a semi-custom instance.

# 0.4.3
- Fixed bug in x86 interval `OR` function ([#395](https://github.com/mkeeter/fidget/pull/395)),
  thanks [@Wulfsta](https://github.com/Wulfsta)
- Bumped many dependencies

# 0.4.2
- Change `depth` member in `GeometryPixel` from `u32` to `f32` ([#381](https://github.com/mkeeter/fidget/pull/381))
- Fixed memory corruption in a subset of x86 interval JIT functions, revealed
  by changes in `rustc 1.93`'s codegen.

# 0.4.1
- Add `fidget-bytecode` crate (exported as `fidget::bytecode`), which is a
  binary representation of register instruction tapes.
- Restore `fidget::shapes` module, which was extracted to `fidget-shapes` but
  accidentally not added to the top-level crate.
- Add `Shape::<F, Transformed>::transform()` to get the transform from a shape.

# 0.4.0
## Splitting into multiple crates
The focus of this release is splitting `fidget` into a set of smaller crates,
for improved compile times and modularity.  This brings a clean build of
`fidget` (`time cargo build --release -pfidget`) down from 76 to 45 seconds on
my laptop, a significant improvement!

For the most part, this should be transparent: each smaller crate is re-exported
by the `fidget` root crate.  However, a few things got moved around to improve
modularity:

- Image (bitmap and heightmap) rendering is moved from `fidget::render` to a
  separate `fidget::raster` module.  Anything which was used by both image and
  mesh rendering remains in `fidget::render`.
- `View2` and `View3` have moved to `fidget::gui`

The helper crates can be enabled with fine-grained features on the root `fidget`
crate, for use cases where a smaller `fidget` is helpful.

## Other changes
- Return `DoubleEndedIterator` from `RegTape::iter()` and `SsaTape::iter()`,
  making it easier to iterate in reverse order.
- Tighter interval bounds on `sin` and `cos` (thanks @alexneufeld)

# 0.3.9
- Fix panic in tape construction if a multi-output expression has a constant as
  an output.
- Add `Function::can_simplify` to check whether a `Function` can _ever_ be
  simplified (if not, then interval evaluation isn't as useful).
- Fix invalid access when doing bulk evaluation on a `Function` with more than
  one output.  This caused a panic using the VM evaluator, and a segfault
  (typically) using the JIT evaluator.
- Make `PartialEq` for `Tree` objects do deep comparisons, instead of shallow
  (pointer) equality
    - This is more expensive, but matches typical data structures in Rust
    - `Tree::ptr_eq` can be used to perform shallow equality checks
- Changed 3D image rendering to saturate when voxels are touching the camera.
  Saturated voxels snap to the image's depth and have a normal of `[0, 0, 1]`.
- Replaced `view` in `ImageRenderConfig`, `VoxelRenderConfig`, and
  `mesh::Settings` with a generic `world_to_model` matrix, for more flexibility
  when rendering.
- Add mathematical constants for Rhai scripts (`PI`, `E`, `TAU`...)
- Add `std::ops::Neg` implementation for `Vec2,3,4` types, in both Rust and
  Rhai.
- Remove `Shape::apply_transform`; there were too many ways to apply transforms
  to shapes, and having mutable operations on a handle passed by `Clone` opens
  up possibilities for confusion.  Here's the new plan:
    - When using high-level algorithms (e.g. meshing and rendering), the
      world-to-model transform is now *only* set by the `world_to_model` matrix
      in the config or settings object (`ImageRenderConfig`,
      `VoxelRenderConfig`, `mesh::Settings`)
    - When using a `Shape` directly, a transform can be set with
      `Shape::with_transform`.  This returns a new `Shape<F, Transformed>`,
      where `Transformed` is a marker type indicating that the transform field
      is `Some(..)`.  `Shape::with_transform` is a one-way operation: it's only
      available on `Shape<F>` (which is actually now `Shape<F, ()>`).  Note that
      high-level operations require a `Shape<F, ()>`, because they set the
      transform themselves!
- Add `vec2([..])` and `vec3([..])` functions to Rhai environment
- Fix `remap_affine` composition; previously, it applied operations in the wrong
  order given multiple affine transformations.
- New shapes: `Rectangle`, `Box`, `Rotate(X|Y|Z)`, `Blend`, `Plane`,
  `ScaleUniform`, `RevolveY`, `ExtrudeZ`, `LoftZ`
- Added ordered constructors to Rhai bindings, e.g. `rectangle([0,0], [1,1])`.
  These are only available if a previous constructor didn't use the same
  function prototype.
- Added `cancel: CancelToken` to `fidget::mesh::Settings`
    - `Octree::build` now returns an `Option<..>`, which is `None` if it was
      cancelled
- Removed `Settings` from `Octree::walk_dual`, because we aren't actually doing
  any multithreading
- Switched various mesh functions to take `Settings` by reference instead of by
  value, because `CancelToken` is not `Copy`.
- Make Rhai `vec2(..)` and `vec3(..)` functions idempotent, i.e.
  `vec2(vec2(..))` now works.
- Optimize `atan2` interval evaluation

# 0.3.8
- Bug fix: `Image::height()` was returning width instead!
- Add `#[derive(PartialEq)]` to `View2` and `View3`
- Improve rendering at small images sizes
    - Previously, we rendered at least one tile of size `cfg.tile_sizes[0]`
    - Now, we pick the smallest possible tile size for the root tiles; if we're
      rendering a 32×32 image with tile sizes of `[128, 32, 8]`, then we'll
      render a single 32×32 tile (instead of 128×128)
    - As part of this change, a few functions were removed from the `TileSizes`
      public API; they're now attached to an internal `struct TileSizesRef`.
- Add a new `trait ShapeVisitor` and `pub fn visit_shapes(..)` for introspection
  into shapes and transforms defined in the `shapes` module.  This is expected
  to be useful for automatically generated scripted bindings (indeed,
  `fidget::rhai` now uses it).
- Added more document to `fidget::shapes`
- Made `fidget::rhai::shapes::register_shape` private
- Significant changes to 2D rendering API:
    - Changed `fidget::render::render2d` to always return an
      `Image<DistancePixel>`, which encodes either a distance sample or details
      on fill at that point.
    - Removed the `trait RenderMode`, which was previously used to generate
      pixel samples from a distance field.
    - Added `ImageRenderConfig::pixel_perfect`, which forces sampling down to
      individual pixels.
    - Added `fidget::render::effects::{to_rgba_bitmap, to_debug_bitmap,
      to_rgba_distance}` to post-process an `Image<DistancePixel>`.  These
      replace the previous `RenderMode` objects for generating specific flavors
      of image.
    - Note that **approximate SDFs are entirely removed**; they were not
      substantially faster, added complexity, and looked bad.
- Add `#[facet(default = ...)]` annotations to relevant fields in
  `fidget::shapes`.
    - These annotations are used in the Rhai bindings to build shapes without
      specifying every field, e.g. `circle(1)` leaves the center as a default
      value.
- Fix issue where `Shape::eval_*` functions would return an empty slice if there
  were no active variables in the shape; it now returns a slice that's the
  correct size (i.e. matching the input slices).
- In Rhai bindings, `FromDynamic` now takes the field's default value as a hint,
  which may be used when promoting other types.  For example, if you pass a
  `vec2` (instead of a `vec3`) to both `Move` and `Scale`, the `z` component
  will be set to 0 for `Move` and 1 for `Scale`.
- Add helper functions to destructure and rebuild `Canvas2`, `Canvas3`, `View2`,
  and `View3` into their component values.
- Rename `fidget::{shapes, rhai}::vec` to `fidget::{shapes, rhai}::types`
- Add more common types used in shapes and Rhai bindings:
    - `Axis` is a unit `Vec3`
    - `Plane` is an `Axis` and offset
- Add `Reflect` shape, as well as `ReflectX/Y/Z`
- **Removed** `fidget::rhai::Engine` and `fidget::rhai::Axes`
    - Previously, `fidget::rhai::Engine` wrapped a Rhai engine and
      Fidget-specific functionality
    - The internals of `Engine` were tightly coupled to `fidget-viewer`, in ways
      that weren't useful for other GUIs.
    - Now, `fidget::rhai::engine()` returns a `rhai::Engine` object with Fidget
      types pre-installed, but without the wrapper type.
    - The Rhai `draw(..)` and `draw_rgb(..)` functions are moved into
      `fidget-viewer`, because they're specific to that one GUI (`fidget-cli` is
      also aware of `draw`, but now has its own simpler implementation).
- Move `Vec2/3/4`, `Axis`, `Plane` into `fidget::shapes::types` instead of
  re-exporting them in `fidget::shapes`.
- Make `fidget::shapes::types::{Value, Type}` public; these represent types
  which can be used in shapes (with ergonomic Rhai bindings).
- Fix missing local optimizations in `Context::import` (e.g. `x * 0 => 0`)
- Rename `remap_xyz(..)` to just `remap(..)` in Rhai bindings; add a
  two-argument version which leaves `z` unchanged

# 0.3.7
- Small release to fix an issue with 0.3.6 being published with invalid local
  changes (I thought `cargo` prevented this, dunno how it happened)
- Mark functions on `Interval` and `Grad` as `#[inline]`, to improve performance
  when those types are used outside of the Fidget crate itself.
- Make `fidget::rhai` submodules visible (`vec`, `shape`, `tree`) for
  finer-grained usage outside of Fidget.
- Update to Rust 2024 edition, set minimum `rustc` version to 1.87
- Update dependencies; remove some that have become unused

# 0.3.6
- Change `Option<ThreadPool<'a>>` to `Option<&'a ThreadPool>` throughout the
  codebase; moving the reference out of the `ThreadPool` eliminates the need for
  a separate `rayon::ThreadPool` object on the stack.
- Significant rewrite of meshing!  It now uses the same `Option<&ThreadPool>`
  type and is multithreaded using Rayon, meaning it can work in WebAssembly.
- Changed 3D rendering and effects functions to use a new `GeometryBuffer` type,
  which combines depth and normal data into a single image.
- Add `fidget::gui` module, which defines `Canvas2` and `Canvas3`. The canvas
  types are stateful abstractions around a GUI canvas, with support for cursor
  interactions.
- Change `ImageSize::transform_point` and `VoxelSize::transform_point` to take
  a point with `i32` coordinates (instead of `f32`).  This helps us distinguish
  between screen (pixel) and world (floating-point) coordinates at the type
  level.
- Add `Tree::remap_affine` (and `TreeOp::RemapAffine`) to perform affine
  transformations on math expressions.  These transformations are composable;
  two affine transforms will be combined into a single transform if stacked
  together.
- Major updates to the Rhai standard library and default bindings:
    - Add `vec2`, `vec3`, `vec4` types
    - Shapes are now constructed with object maps
    - Added documentation in `fidget::rhai::docs` module

# 0.3.5
- Added `#[derive(Serialize, Deserialize)]` to `View2` and `View3`
- Make `TranslateHandle` take a `const N: usize` parameter
- Use `TranslateHandle` in `View2` (previously, it was only used in `View3`)
- Make `translate` and `rotate` functions borrow their respective handle,
  instead of taking it by value.
- Fix docstring for `AndRegImm`, `AndRegReg`, `OrRegImm`, and `OrRegReg`
- Add `cancel: CancelToken` to 2D and 3D rendering configuration objects; this
  is a shared `Arc<AtomicBool>` which can be used to stop rendering.  The
  returned type is now an `Option<...>`, where `None` indicates that rendering
  was cancelled.
- Fix inconsistency between JIT and VM evaluator when performing interval
  evaluation of `not([NAN, NAN])`.
- Propagate `NAN` values through `and` and `or` operations on intervals.
- Add a new `Image<P>` generic image type (wrapping a `Vec<P>`, `width`, and
  `height`).
    - Define `DepthImage`, `NormalImage`, and `ColorImage` specializations
    - Use these types in 2D and 3D rendering
- Remove `Grad::to_rgb` in favor of handling it at the image level
- Add `fidget::render::effects` module for post-processing rendered images:
    - Combining depth and normal images into a shaded image
    - Denoising normals to fix back-facing samples
    - Computing and applying screen-space ambient occlusion
- Optimize implementation of interval `modulo` for cases where the right-hand
  argument is a positive constant value (which is the most common when using it
  for domain repetition)
- Update many dependencies to their latest versions

## WebAssembly building notes
Due to [`getrandom#504`](https://github.com/rust-random/getrandom/pull/504),
crates which use Fidget as a library **and** compile to WebAssembly must
select a `getrandom` backend.  This can be done either on the command line
(`RUSTFLAGS='--cfg getrandom_backend="wasm_js"'`) or in a `.cargo/config.toml`
configuration file (e.g. [this file](https://github.com/mkeeter/fidget/tree/main/.cargo/config.toml)
in Fidget itself).

See
[the `getrandom` docs](https://docs.rs/getrandom/latest/getrandom/#webassembly-support)
for more details on why this is necessary.

# 0.3.4
- Add `GenericVmFunction::simplify_with` to simultaneously simplify a function
  and pick a new register count for the resulting tape
- Add bidirectional conversions between `JitFunction` and `GenericVmFunction`
  (exposing the inner data member)
- Add a new `TileSizes(Vec<usize>)` object representing tile sizes used during
  rendering.  Unlike the previous `Vec<usize>`, this data type checks our tile
  size invariants at construction.  It is used in the `struct RenderConfig`.
- Rethink rendering and viewport configuration:
    - Add a new `RegionSize<const N: usize>` type (with `ImageSize` and
      `VoxelSize` aliases), representing a render region.  This type is
      responsible for the screen-to-world transform
    - Add `View2` and `View3` types, which stores the world-to-model
      transform (scaling, panning, etc)
    - Image rendering uses both `RegionSize` and `ViewX`; this means that we
      can now render non-square images!
    - Meshing uses just a `View3`, to position the model within the ±1 bounds
    - The previous `fidget::shape::Bounds` type is removed
    - Remove `fidget::render::render2d/3d` from the public API, as they're
      equivalent to the functions on `ImageRenderConfig` / `VoxelRenderConfig`
- Move `RenderHints` into `fidget::render`
- Remove fine-grained features from `fidget` crate, because we aren't actually
  testing the power-set of feature combinations in CI (and some were breaking!).
  The only remaining features are `rhai`, `jit` and `eval-tests`.
- Add new `ShapeVars<T>` type, representing a map from `VarIndex -> T`.  This
  type is used for high-level rendering and meshing of `Shape` objects that
  include supplementary variables
- Add `Octree::build_with_vars` and `Image/VoxelRenderConfig::run_with_vars`
  functions for shapes with supplementary variables
- Change `ShapeBulkEval::eval_v` to take **single** variables (i.e. `x`, `y`,
  `z` vary but each variable has a constant value across the whole slice).  Add
  `ShapeBulkEval::eval_vs` if `x`, `y`, `z` and variables are _all_ changing
  through the slices.
- Add a new `GenericVmTape<N>` type, and use it for VM evaluation.  Previously,
  the `GenericVmFunction<N>` type implemented both `Tape` and `Function`.
- Add `vars()` to `Function` trait, because there are cases where we want to get
  the variable map without building a tape (and it must always be the same).
- Fix soundness bug in `Mmap` (probably not user-visible)
- Add `Send + Sync + Clone` bounds to the `trait Tape`, to make them easily
  shared between threads.  Previously, we used an `Arc<Tape>` to share tapes
  between threads, but tapes were _already_ using an `Arc<..>` under the hood.
- Changed `Tape::recycle` from returning a `Storage` to returning an
  `Option<Storage>`, as tapes may now be shared between threads.
- Use Rayon for 2D and 3D rasterization
    - The `threads` member of `VoxelRenderConfig` and `ImageRenderConfig` is now
      a `Option<ThreadPool>`, which can be `None` (use a single thread),
      `Some(ThreadPool::Global)` (use the global Rayon pool), or
      `Some(ThreadPool::Custom(..))` (use a user-provided pool)
    - This is a step towards WebAssembly multithreading, using
      `wasm-bindgen-rayon`.
    - `ThreadCount` is moved to `fidget::mesh`, because that's the only place
      it's now used
        - The plan is to switch to Rayon for meshing as well, eventually
- Tweak `View2` and `View3` APIs to make them more useful as camera types

# 0.3.3
- `Function` and evaluator types now produce multiple outputs
    - `MathFunction::new` now takes a slice of nodes, instead of a single node
    - All of the intermediate tape formats (`SsaTape`, etc) are aware of
      multiple output nodes
    - Evaluation now returns a slice of outputs, one for each root node (ordered
      based on order in the `&[Node]` slice passed  to `MathFunction::new`)
- `RegisterAllocator` no longer binds SSA register 0 to physical register 0 by
  default. If you don't know what this means, don't worry about it.

# 0.3.2
- Added `impl IntoNode for Var`, to make handling `Var` values in a context
  easier.
- Added `impl From<TreeOp> for Tree` for convenience
- Added `Context::export(&self, n: Node) -> Tree` to make a freestanding `Tree`
  given a context-specific `Node`.
- Fix possible corruption of `x24` during AArch64 float slice JIT evaluation,
  due to incorrect stack alignment.
- Added `Context::deriv` and `Tree::deriv` to do symbolic differentiation of
  math expressions.

# 0.3.1
The highlight of this release is the `fidget::solver` module, which implements
the Levenberg-Marquardt algorithm to minimize a system of equations (represented
as `fidget::eval::Function` objects).  It's our first official case of using
Fidget's types and traits for things _other than_ pure implicit surfaces!

- Fixed a bug in the x86 JIT which could corrupt registers during gradient
  (`grad_slice`) evaluation
- Renamed `Context::const_value` to `Context::get_const` and tweaked its return
  type to match `Context::get_var`.
- Added `impl From<i32> for Tree` to make writing tree expressions easier
- Removed `Error::ReservedName` and `Error::DuplicateName`, which were unused
- Add the `fidget::solver` module, which contains a simple solver for systems of
  equations.  The solver requires the equations to implement Fidget's `Function`
  trait.  It uses both point-wise and gradient evaluation to solve for a set of
  `Var` values, using the Levenberg-Marquardt algorithm.
- Add `Tree::var()` and `impl TryFrom<Tree> for Var`

# 0.3.0
- Major refactoring of core evaluation traits
    - The lowest-level "thing that can be evaluated" trait has changed from
      `Shape` (taking `(x, y, z)` inputs) to `Function` (taking an arbitrary
      number of variables).
    - `Shape` is now a wrapper around a `F: Function` instead of a trait.
    - Shape evaluators are now wrappers around `E: BulkEvaluator` or `E:
      TracingEvaluator`, which convert `(x, y, z)` arguments into
      list-of-variables arguments.
    - Using the `VmShape` or `JitShape` types should be mostly the same as
      before; changes are most noticeable if you're writing things that are
      generic across `S: Shape`.
- Major refactoring of how variables are handled
    - Removed `VarNode`; the canonical variable type is `Var`, which is its own
      unique index.
    - Removed named variables, to make `Var` trivially `Copy + Clone`.
    - Added `vars()` method to `Function` trait, allowing users to look up the
      mapping from variable to evaluation index.  A `Var` now represents a
      persistent identity from `Tree` to `Context` to `Function` evaluation.
    - Move `Var` and `VarMap` into `fidget::vars` module, because they're no
      longer specific to a `Context`.
    - `Op::Input` now takes a `u32` argument, instead of a `u8`
- Fixed a bug in the AArch64 JIT would which could corrupt certain registers
  during interval evaluation.

# 0.2.7
This release brings us to opcode parity with `libfive`'s operators, adding
`atan2` and various rounding operations.  In addition, there are a few new APIs
and rearrangements in preparation for larger refactoring to come.

- Changed to 2D rendering API to support render modes which use linear
  interpolation to process full / empty regions
    - Specifically, `RenderMode::interval` now returns an `IntervalAction`,
      which can be `Fill(..)`, `Recurse`, or `Interpolate`.
    - Modify `SdfRenderMode` use this interpolation; the previous pixel-perfect
      behavior is renamed to `SdfPixelRenderModel`
    - Make `RenderMode` trait methods static, because they weren't using `&self`
    - Change signature of `fidget::render::render2d` to pass the mode only as a
      generic parameter, instead of an argument
- Add new operations: `floor`, `ceil`, `round`, `atan2`
- Changed `BulkEvaluator::eval` signature to take x, y, z arguments as `&[T]`
  instead of `&[f32]`.  This is more flexible for gradient evaluation, because
  it allows the caller to specify up to three gradients, without pinning them to
  specific argument.
- Moved `tile_sizes_2d`, `tile_sizes_3d`, and `simplify_tree_during_meshing`
  into a new `fidget::shape::RenderHits` trait.  This is a building block for
  generic (_n_-variable) function evaluation.

# 0.2.6
This is a relatively small release; there are a few features to improve the
WebAssembly demo, bug fixes and improvements for very deep `Tree` objects, and
one more public API.

- Added `VmShape` serialization (using `serde`), specifically
    - `#[derive(Serialize, Deserialize)}` on `VmData`
    - `impl From<VmData<255>> for VmShape { .. }`
- Fixed stack overflows when handling very deep `Tree` objects
    - Added a non-recursive `Drop` implementation
    - Rewrote `Context::import` to use the heap instead of stack
- Updated `Context::import` to cache the `TreeOp → Node` mapping, which is a
  minor optimization (probably only relevant for unreasonably large `Tree`
  objects)
- Made `fidget::render::RenderHandle` public and documented

# 0.2.5
The highlight of this release is native Windows support (including JIT
compilation).  Everything should work out of the box; please open an issue if
things are misbehaving.

There are a handful of API and feature changes as well:

- Removed `threads` parameter from various `Settings` objects when targeting
  `wasm32`, so that it's harder to accidentally spawn threads (which would
  panic).
- Removed `min_depth` / `max_depth` distinction in meshing; this doesn't
  actually guarantee manifold models
  (see [this scale-invariant adversarial model](https://www.mattkeeter.com/blog/2023-04-23-adversarial/)),
  so the extra complexity isn't worth it.
- Added Windows support (including JIT)
- Removed `write-xor-execute` feature, which was extra cognitive load that no
  one had actually asked for; if you care about it, let me know!

# 0.2.4
The highlight of this release is a refactoring of how shapes are handled in Rhai
scripts: instead of being built from thunks (unevaluated closures) and evaluated
in `draw(..)` and `draw_rgb(..)`, they are built directly using a new `Tree`
object.  This makes writing scripts more ergonomic:

```rust
// Before
fn circle(cx, cy, r) {
   |x, y| {
       sqrt((x - cx) * (x - cx) +
            (y - cy) * (y - cy)) - r
   }
}

// After
fn circle(cx, cy, r) {
    let ax = axes();
    sqrt((ax.x - cx) * (ax.x - cx) +
         (ax.y - cy) * (ax.y - cy)) - r
}
```

The change is even more noticeable on higher-level functions (functions which
operate on shapes):

```rust
// Before
fn intersection(a, b) {
    |x, y| {
        max(a.call(x, y), b.call(x, y))
    }
}

// After
fn intersection(a, b) {
    a.max(b)
}
```

## Detailed changelog
- Add helper function `Context::if_nonzero_else` to build conditionals (using
  the logical operators added in version 0.2.3)
- Add `fidget::context::{Tree, TreeOp}`.  These types allow construction of math
  trees without a parent `Context` (and therefore without deduplication); the
  resulting trees can be loaded into a `Context` using `Context::import`.  This
  replaces the `BoundNode` and `BoundContext` types (previously only available
  for unit tests).
- Remove `Context::remap_xyz` in favor of lazy remapping with `Tree::remap_xyz`.
- Use `Tree` in Rhai scripts, removing the per-script `Context`.  This is an API
  change: previously, shapes in Rhai were thunks evaluated during calls to
  `draw(..)`; now, shapes in Rhai are `Tree` objects, and there's much less
  function wrangling required.
- Remove the distinction between variables and inputs (by removing all
  `Var`-related functions and opcodes).  This was over-engineered; the plan
  going forward will be to support functions with _N_ inputs (currently fixed to
  3, `x`/`y`/`z`).
- Improved robustness of `viewer` application when editors move files instead of
  writing to them directly.
- Add Rhai bindings for all new opcodes
- Tweak JIT calling convention to take an array of inputs instead of X, Y, Z
  arguments.

# 0.2.3
- Fix a possible panic during multithreaded 3D rendering of very small images
- Add `compare` operator (equivalent to `<=>` in C++ or `partial_cmp` in Rust,
  with the difference that unordered results are returned as `NAN`)
- Fix a bug in the x86 JIT evaluator's implementation of interval `abs`
- Add generic `TransformedShape<S>`, representing a shape transformed by a 4x4
  homogeneous matrix.  This replaces `RenderConfig::mat` as the flexible
  strategy for rotation / scale / translation / perspective transforms, e.g. for
  interactive visualization (where you don't want to remap the underlying shape)
- Introduce a new `Bounds` type, representing an X/Y/Z region of interest for
  rendering or meshing.  This overlaps somewhat with `TransformedShape`, but
  it's ergonomic to specify render region instead of having to do the matrix
  math every time.
    - Replaced `RenderConfig::mat` with a new `bounds` member.
    - Added a new `bounds` member to `mesh::Settings`, for octree construction
- Move `Interval` and `Grad` to `fidget::types` module, instead of
  `fidget::eval::types`.
- Fix an edge case in meshing where nearly-planar surfaces could produce
  vertices far from the desired position.
- Add the `modulo` (Euclidean remainder) operation
- Add logical operations (`and`, `or`, `not`), which can be used to build
  pseudo-conditionals which are simplified by the `TracingEvaluator`.

# 0.2.2
- Added many transcendental functions: `sin`, `cos`, `tan`, `asin`, `acos`,
  `atan`, `exp`, `ln`
- Implemented more rigorous testing of evaluators, fixed a bunch of edge cases
  (mostly differences in `NAN` handling between platforms)
- Tweaks to register allocator, for a small performance improvement

# 0.2.1
- Changed `fidget::eval::Vars` to borrow instead of use an `Arc`
- Properly pre-allocated `mmap` regions based on estimated size
- Bump dependencies, fixing a Dependabot warning about `atty` being unmaintained
- Fixed performance regressions in 3D rendering
- Added `wasm32-unknown-unknown` target to CI checks
- Reordered load/store generation so that register allocation generates linear
  code ("linear" in the type-system sense).
- Small optimizations to register allocation
- Added unit tests for rendering correctness

# 0.2.0: The Big Refactoring
This release includes a significant amount of reorganization and refactoring.
There are two main sets of changes, along with some minor tweaks.

## Completely revamped evaluation traits
Previously, evaluation was tightly coupled to the `Tape` type, and individual
evaluators were tightly bound to a specific tape.  Upon reflection, both of
these decisions were reconsidered:

- We may want to use Fidget's algorithms on implicit models that aren't defined
  as tapes, so the evaluation traits should be more generic
- The previous code put a great deal of effort into reusing evaluator
  workspaces, but it was hard; it turns out that it's much cleaner to have
  evaluators own their workspaces but **not** own their tapes

These changes can be seen in the new `fidget::eval::Shape` trait, which replaces
(but is not equivalent to) the previous `fidget::eval::Family` trait.

## Compiler reorganization
Compiler modules are reorganized to live under `fidget::compiler` instead of
being split between `fidget::ssa` and `fidget::vm`.

## Other small changes
- Improve meshing quality (better vertex placement, etc)
- Add parallelism to meshing implementation, configured by the new
  `fidget::mesh::Settings`.
- Added documentation to `fidget::mesh` modules

# 0.1.4
- Added support for `aarch64-unknown-linux-*` to the JIT compiler; previously,
  `aarch64` was only supported on macOS.
- Added initial meshing support in the `fidget::mesh` module, gated by the
  `mesh` feature (enabled by default).

# 0.1.3
- Added `x86_64` backend for the JIT compiler

# 0.1.0 - 0.1.2
- Initial release to [crates.io](https://crates.io/crates/fidget)
- Several point releases to get [docs.rs](https://docs.rs/fidget/latest/fidget/) working
