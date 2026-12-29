/// Merge all tile stages into a pixel array
@group(2) @binding(1) var<storage, read_write> tile64_zmin: array<atomic<u32>>;
@group(2) @binding(2) var<storage, read_write> tile16_zmin: array<atomic<u32>>;
@group(2) @binding(3) var<storage, read_write> tile4_zmin: array<atomic<u32>>;
@group(2) @binding(4) var<storage, read_write> voxels: array<u32>;

// Dispatched as an 2D workgroup across `image_size.div_ceil(8)` pixels
@compute @workgroup_size(8, 8)
fn merge_main(
    @builtin(global_invocation_id) global_id: vec3u
) {
    // Clamp to render size (which is always >= image size)
    if global_id.x >= config.image_size.x ||
       global_id.y >= config.image_size.y
    {
        return;
    }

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

    // Clamp to image z size and write to the heightmap
    voxels[index1] = min(out, config.image_size.z);
    if out != prev {
        config.upmerge[3] += 1;
    }

    // Copying from high-res to low-res tiles is deliberately racey, because
    // it's to improve the odds of raymarching early-exit (but is not required
    // for correctness)

    // Copy from voxels to tile4_zmin
    {
        if global_id.x >= size4.x || global_id.y >= size4.y {
            return;
        }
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
            let prev = atomicLoad(&tile4_zmin[index]);
            if prev != new_zmin {
                config.upmerge[0] += 1;
            }
            atomicMax(&tile4_zmin[index], new_zmin);
        }
    }

    // Copy from tile4_zmin to tile16_zmin
    {
        if global_id.x >= size16.x || global_id.y >= size16.y {
            return;
        }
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
            let prev = atomicLoad(&tile16_zmin[index]);
            if prev != new_zmin {
                config.upmerge[1] += 1;
            }
            atomicMax(&tile16_zmin[index], new_zmin);
        }
    }

    // Copy from tile16_zmin to tile64_zmin
    {
        if global_id.x >= size64.x || global_id.y >= size64.y {
            return;
        }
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
            let prev = atomicLoad(&tile64_zmin[index]);
            if prev != new_zmin {
                config.upmerge[2] += 1;
            }
            atomicMax(&tile64_zmin[index], new_zmin);
        }
    }
}
