use anyhow::Result;
use clap::Parser;
use env_logger::Env;

use fidget::wgpu::Context as _;

/// Simple test program
#[derive(Parser)]
#[clap(author, version, about, long_about = None)]
struct Args {
    /// Save rendered frames to a file
    #[clap(long)]
    save_frames: bool,
}

////////////////////////////////////////////////////////////////////////////////

fn run_sweep<F>(
    tree: fidget::context::Tree,
    mat: F,
    name: &'static str,
    image_size: fidget::render::VoxelSize,
    save_frames: bool,
) -> Result<()>
where
    F: Fn(i64, i64) -> nalgebra::Matrix4<f32>,
{
    let gpu = pollster::block_on(fidget::wgpu::Gpu::init())?;
    let vm_shape = fidget::vm::VmShape::from_tree(&tree);
    let shape = gpu.build_render_shape(&vm_shape)?;

    let ctx = fidget::wgpu::voxel::render::Context::new(&gpu);
    let mut workspace = ctx.workspace();
    let mut buffers = ctx.buffers(image_size)?;

    let merge_ctx = fidget::wgpu::voxel::merge::Context::new(&gpu);
    let mut merge_workspace = merge_ctx.workspace();
    let mut merge_buf = merge_ctx.buffers(image_size)?;

    let ssao_ctx = fidget::wgpu::voxel::ssao::Context::new(&gpu);
    let mut ssao_workspace = ssao_ctx.workspace();
    let mut ssao_buf = ssao_ctx.buffers(image_size.into())?;

    let shade_ctx = fidget::wgpu::voxel::shade::Context::new(&gpu);
    let mut shade_buf = shade_ctx.buffers(image_size)?;
    let mut shade_workspace = shade_ctx.workspace();
    let mut out = gpu.read_buffer_for(shade_buf.output());

    let mut times = vec![];
    const N: i64 = 300;
    for i in 0..=N {
        let world_to_model = mat(i, N);
        let cfg = fidget::wgpu::voxel::render::Settings {
            world_to_model,
            ..Default::default()
        };

        let start = std::time::Instant::now();

        ctx.submit(&shape, cfg, &mut workspace, &mut buffers)?;
        merge_buf.reset();
        merge_ctx.submit(
            &buffers,
            fidget::wgpu::voxel::merge::Settings {
                denoise: true,
                z_scale: 1.0,
            },
            &mut merge_workspace,
            &mut merge_buf,
        )?;
        ssao_ctx.submit(&merge_buf, (), &mut ssao_workspace, &mut ssao_buf)?;
        shade_ctx.submit(
            &merge_buf,
            Some(&ssao_buf),
            &mut shade_workspace,
            &mut shade_buf,
        )?;
        gpu.copy(shade_buf.output(), &mut out)?;
        let data = gpu.map_image(&mut out);
        let image = data.image();
        let elapsed = start.elapsed();
        if i != 0 {
            times.push(elapsed);
        }

        if save_frames {
            image::save_buffer(
                format!("frames/{name}_{i:03}.png"),
                image.as_bytes(),
                image.width().try_into().unwrap(),
                image.height().try_into().unwrap(),
                image::ColorType::Rgba8,
            )?;
        }
    }

    let times_micros = times
        .iter()
        .map(|t| i64::try_from(t.as_micros()).expect("time overflowed i64"))
        .collect::<Vec<i64>>();
    let mean_frame_time = times_micros.iter().sum::<i64>() / N;
    let stdev = ((times_micros
        .iter()
        .map(|t| (mean_frame_time - *t).pow(2))
        .sum::<i64>()
        / (N - 1)) as f64)
        .sqrt() as i64;
    println!(
        "{name}: {}.{} ± {}.{} ms ({N} samples)",
        mean_frame_time / 1000,
        mean_frame_time % 1000,
        stdev / 1000,
        stdev % 1000,
    );
    Ok(())
}

fn main() -> Result<()> {
    env_logger::Builder::from_env(Env::default().default_filter_or("info"))
        .init();

    let args = Args::parse();
    if args.save_frames {
        std::fs::DirBuilder::new()
            .recursive(true)
            .create("frames")?;
    }

    let world_to_model = |i, n| {
        let s = 1.0 / 0.7;
        let scale = nalgebra::Scale3::new(s, s, s);
        let roll = nalgebra::Rotation3::new(
            nalgebra::Vector3::z() * i as f32 / n as f32
                * std::f32::consts::PI
                * 2.0,
        );
        let pitch = nalgebra::Rotation3::new(
            nalgebra::Vector3::x() * 60.0 * std::f32::consts::PI / 180.0,
        );
        let mut camera = nalgebra::Transform3::identity();
        *camera.matrix_mut().get_mut((3, 2)).unwrap() = 0.3; // perspective
        roll.to_homogeneous()
            * pitch.to_homogeneous()
            * scale.to_homogeneous()
            * camera.to_homogeneous()
    };

    let tree = fidget::context::Tree::from_text(
        include_bytes!(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/../../models/colonnade.vm"
        ))
        .as_slice(),
    )?;
    run_sweep(
        tree,
        world_to_model,
        "colonnade",
        1024.into(),
        args.save_frames,
    )?;

    Ok(())
}
