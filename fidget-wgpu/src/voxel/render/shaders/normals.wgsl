// Render normals and merge tiles
@group(2) @binding(0) var<storage, read> tile_tape: array<u32>;
@group(2) @binding(1) var<storage, read_write> tile64_zmin: array<atomic<u32>>;
@group(2) @binding(2) var<storage, read_write> tile16_zmin: array<atomic<u32>>;
@group(2) @binding(3) var<storage, read_write> tile4_zmin: array<atomic<u32>>;
@group(2) @binding(4) var<storage, read_write> voxels: array<u32>;
@group(2) @binding(5) var<storage, read_write> image_out: array<GeometryPixel>;

@compute @workgroup_size(8, 8)
fn normals_main(
    @builtin(global_invocation_id) global_id: vec3u,
) {
    // Clamp to render size (which is always >= image size)
    if global_id.x >= config.image_size.x ||
       global_id.y >= config.image_size.y
    {
        return;
    }

    let z = merge_down(global_id.xy);
    do_normals(global_id.xy, z);
    merge_up(global_id.xy);
}

/// Merge from low-res filled tiles into the voxels array
fn merge_down(global_id: vec2u) -> u32 {
    // Precompute useful sizes
    let size64 = div_ceil_3u(config.image_size, 64);
    let size16 = div_ceil_3u(config.image_size, 16);
    let size4 = div_ceil_3u(config.image_size, 4);

    // Compute indices within tile data (using render size bounds)
    let index64 = global_id.x / 64 + global_id.y / 64 * size64.x;
    let index16 = global_id.x / 16 + global_id.y / 16 * size16.x;
    let index4 = global_id.x / 4 + global_id.y / 4 * size4.x;
    let index1 = global_id.x + global_id.y * config.image_size.x;

    // Merge larger tiles into the voxels image
    let prev = voxels[index1];
    var out = prev;
    out = max(out, atomicLoad(&tile64_zmin[index64]));
    out = max(out, atomicLoad(&tile16_zmin[index16]));
    out = max(out, atomicLoad(&tile4_zmin[index4]));

    // Clamp to image z size and write to the heightmap if it has changed
    out = min(out, config.image_size.z);
    if out != prev {
        voxels[index1] = out;
    }
    return out;
}

/// Merge from high-res images back into low-res images
///
/// Copying from high-res to low-res tiles is deliberately racey, because
/// it's to improve the odds of raymarching early-exit (but is not required
/// for correctness).
fn merge_up(global_id: vec2u) {
    // Precompute useful sizes
    let size64 = div_ceil_3u(config.image_size, 64);
    let size16 = div_ceil_3u(config.image_size, 16);
    let size4 = div_ceil_3u(config.image_size, 4);

    // Copy from voxels to tile4_zmin
    if global_id.x >= size4.x || global_id.y >= size4.y {
        return;
    } else {
        var all_present = true;
        var new_zmin = 0xFFFFFFFu;
        let corner = global_id.xy;
        for (var i=0u; i < 4u && all_present; i++) {
            for (var j=0u; j < 4u && all_present; j++) {
                let pos = global_id.xy * 4 + vec2u(i, j);
                if pos.x >= config.image_size.x ||
                   pos.y >= config.image_size.y
                {
                    continue;
                }
                let index = pos.x + pos.y * config.image_size.x;
                let v = voxels[index];
                if v != 0 {
                    new_zmin = min(new_zmin, v);
                } else {
                    all_present = false;
                }
            }
        }
        if all_present {
            let index = global_id.x + global_id.y * size4.x;
            atomicMax(&tile4_zmin[index], new_zmin);
        }
    }

    // Copy from tile4_zmin to tile16_zmin
    if global_id.x >= size16.x || global_id.y >= size16.y {
        return;
    } else {
        var all_present = true;
        var new_zmin = 0xFFFFFFFu;
        for (var i=0u; i < 4u && all_present; i++) {
            for (var j=0u; j < 4u && all_present; j++) {
                let pos = global_id.xy * 4 + vec2u(i, j);
                if pos.x >= size4.x || pos.y >= size4.y {
                    continue;
                }
                let index = pos.x + pos.y * size4.x;
                let v = atomicLoad(&tile4_zmin[index]);
                if v != 0 {
                    new_zmin = min(new_zmin, v);
                } else {
                    all_present = false;
                }
            }
        }
        if all_present {
            let index = global_id.x + global_id.y * size16.x;
            atomicMax(&tile16_zmin[index], new_zmin);
        }
    }

    // Copy from tile16_zmin to tile64_zmin
    if global_id.x >= size64.x || global_id.y >= size64.y {
        return;
    } else {
        var all_present = true;
        var new_zmin = 0xFFFFFFFu;
        for (var i=0u; i < 4u && all_present; i++) {
            for (var j=0u; j < 4u && all_present; j++) {
                let pos = global_id.xy * 4 + vec2u(i, j);
                if pos.x >= size16.x || pos.y >= size16.y {
                    continue;
                }
                let index = pos.x + pos.y * size16.x;
                let v = atomicLoad(&tile16_zmin[index]);
                if v != 0 {
                    new_zmin = min(new_zmin, v);
                } else {
                    all_present = false;
                }
            }
        }
        if all_present {
            let index = global_id.x + global_id.y * size64.x;
            atomicMax(&tile64_zmin[index], new_zmin);
        }
    }
}

fn do_normals(global_id: vec2u, z: u32) {
    // One compute thread per pixel in the output image
    let px = global_id.x;
    let py = global_id.y;
    let pixel_index_xy = px + py * config.image_size.x;

    // If we've already written this pixel, then return; because evaluation
    // happens in Z order, it will necessarily supersede the current pixel
    if image_out[pixel_index_xy].depth != 0 {
        return;
    }

    // If this pixel hasn't yet been written in the heightmap, then return
    if z == 0u {
        return;
    }

    // Saturate pixels which are touching the screen
    if z >= config.image_size.z - 1 {
        image_out[pixel_index_xy] = GeometryPixel(
            vec3f(0.0, 0.0, 1.0),
            config.image_size.z
        );
        return;
    }

    // Store gradients with dx, dy, dz in xyz and value in w
    let gx = Value(vec4f(1.0, 0.0, 0.0, f32(px)));
    let gy = Value(vec4f(0.0, 1.0, 0.0, f32(py)));
    let gz = Value(vec4f(0.0, 0.0, 1.0, f32(z)));

    // Compute input values
    let m = transformed_inputs(gx, gy, gz);

    let tape_start = get_tape_start(vec3u(px, py, z));
    var stack = Stack(); // dummy value
    let out = run_tape(tape_start, m, &stack);
    image_out[pixel_index_xy] = GeometryPixel(out.value.v.xyz, z);
}

/// For a given voxel position, return the tape start index
///
/// This is the highest-resolution tape index that is valid for the given
/// position, e.g. preferring tapes specialized to 4x4x4 regions, then
/// 16x16x16, then 64x64x64.
fn get_tape_start(corner_pos: vec3u) -> u32 {
    let index4 = get_tape_offset_for_level(corner_pos, 4u);
    let t4 = tile_tape[index4];
    if t4 != 0 {
        return t4;
    }

    let index16 = get_tape_offset_for_level(corner_pos, 16u);
    let t16 = tile_tape[index16];
    if t16 != 0 {
        return t16;
    }

    let index64 = get_tape_offset_for_level(corner_pos, 64u);
    let t64 = tile_tape[index64];
    if t64 != 0 {
        return t64;
    } else {
        return 0u;
    }
}

