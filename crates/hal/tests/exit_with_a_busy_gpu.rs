//! A process may end while the GPU driver is busy without a crash.
//!
//! NVIDIA's Vulkan driver compiles a pipeline again in the background after some
//! hundred launches, and used to crash when the process ended meanwhile, often
//! enough to notice: a segmentation fault or an abort after all work was done.
//! Where it survived, it often printed "NVVM compilation failed".
//!
//! The test runs this program again as a child, which ends at that moment. It
//! passes without a GPU, and other drivers have nothing to go wrong.

#![cfg(target_os = "linux")]

use std::process::{Command, Stdio};
use std::time::{Duration, Instant};

use cv_hal::gpu::GpuContext;

const CHILD: &str = "CV_TEST_EXIT_CHILD";

/// The driver starts to compile 2.5 to 7.5 seconds after the first launch.
const LONGEST: Duration = Duration::from_secs(12);

/// Whether this is a child, or else runs children for the test `name`.
///
/// Without the shader cache of the driver, every child compiles everything, and
/// the driver sets up its compiler before there is an exit handler of ours. With
/// the cache filled, nothing is compiled until the driver does it in the
/// background, and what it sets up then it frees first.
fn is_child(name: &str) -> bool {
    if std::env::var_os(CHILD).is_some() {
        return true;
    }
    let cache = std::env::temp_dir().join(format!("cv-exit-{}-{name}", std::process::id()));
    std::fs::create_dir_all(&cache).unwrap();
    let run = |count: usize, cached: &str| {
        let spawn = |_| {
            Command::new(std::env::current_exe().unwrap())
                .args([name, "--exact", "--nocapture"])
                .env(CHILD, std::process::id().to_string())
                .env("__GL_SHADER_DISK_CACHE", cached)
                .env("__GL_SHADER_DISK_CACHE_PATH", &cache)
                .stdout(Stdio::piped())
                .stderr(Stdio::piped())
                .spawn()
                .unwrap()
        };
        let children: Vec<_> = (0..count).map(spawn).collect();
        children
            .into_iter()
            .map(|child| child.wait_with_output().unwrap())
            .collect::<Vec<_>>()
    };
    let mut outputs = run(4, "0");
    // The first one fills the cache.
    outputs.extend(run(1, "1"));
    outputs.extend(run(8, "1"));
    let _ = std::fs::remove_dir_all(&cache);
    for output in outputs {
        let errors = String::from_utf8_lossy(&output.stderr);
        assert!(output.status.success(), "{}: {errors}", output.status);
        assert!(!errors.contains("NVVM"), "{errors}");
        println!("{}", String::from_utf8_lossy(&output.stdout));
    }
    false
}

/// A kernel that takes the driver a while to compile, and no other like it.
/// Children of one test share theirs.
fn source(seed: u32) -> String {
    let steps: String = (0..150)
        .map(|i| {
            format!(
                "x = x * {i}.5 + sin(x + f32(id.x * {seed}u));
                 if (x > {i}.0) {{ for (var j = 0u; j < id.x % 64u; j++) {{
                     x = sqrt(abs(x)) + d[j + {i}u]; }} }}\n"
            )
        })
        .collect();
    format!(
        "@group(0) @binding(0) var<storage, read_write> d: array<f32>;
         @compute @workgroup_size(64)
         fn main(@builtin(global_invocation_id) id: vec3<u32>) {{
             var x = d[id.x];
             {steps}
             d[id.x] = x;
         }}"
    )
}

/// Launches kernels until `done`.
fn launch(ctx: &GpuContext, mut done: impl FnMut() -> bool) {
    let buffer = ctx.device.create_buffer(&wgpu::BufferDescriptor {
        label: None,
        size: 1 << 16,
        usage: wgpu::BufferUsages::STORAGE,
        mapped_at_creation: false,
    });
    let seed: u32 = std::env::var(CHILD).unwrap().parse().unwrap();
    let kernels: Vec<_> = (0..6)
        .map(|k| ctx.create_compute_pipeline(&source(seed * 8 + k), "main"))
        .collect();
    while !done() {
        for kernel in &kernels {
            let group = ctx.device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: None,
                layout: &kernel.get_bind_group_layout(0),
                entries: &[wgpu::BindGroupEntry {
                    binding: 0,
                    resource: buffer.as_entire_binding(),
                }],
            });
            for _ in 0..20 {
                ctx.run_kernel(kernel, &[&group], (1, 1, 1), 1000);
            }
        }
        let _ = ctx.device.poll(wgpu::PollType::wait_indefinitely());
    }
}

/// Notices when the driver starts to compile.
#[derive(Default)]
struct Watch {
    /// The first look, which has to come after our own kernels are compiled.
    start: Option<Instant>,
    /// Threads that were at work in the first second: all but the compiler.
    ours: Vec<String>,
}

impl Watch {
    /// Whether the driver compiles, or it has been too long.
    fn is_over(&mut self) -> bool {
        // User time in hundredths of a second.
        let working = std::fs::read_dir("/proc/self/task")
            .unwrap()
            .filter_map(|task| {
                let task = task.unwrap();
                // A thread can end in between.
                let stat = std::fs::read_to_string(task.path().join("stat")).ok()?;
                let (name, rest) = stat.rsplit_once(')').unwrap();
                let time: u32 = rest.split(' ').nth(12).unwrap().parse().unwrap();
                // The driver names its other threads "[..]".
                let is_working = time >= 2 && !name.contains("([");
                is_working.then(|| task.file_name().into_string().unwrap())
            });
        let time = self.start.get_or_insert_with(Instant::now).elapsed();
        if time < Duration::from_secs(1) {
            self.ours = working.collect();
            return false;
        }
        let compiles = working.into_iter().any(|id| !self.ours.contains(&id));
        if compiles || time > LONGEST {
            println!("the driver compiles: {compiles}, after {time:?}");
        }
        compiles || time > LONGEST
    }
}

#[test]
fn a_process_can_end_while_the_driver_compiles() {
    if !is_child("a_process_can_end_while_the_driver_compiles") {
        return;
    }
    let Ok(ctx) = pollster::block_on(GpuContext::init_global()) else {
        return;
    };
    let mut watch = Watch::default();
    launch(ctx, || watch.is_over());
    std::thread::sleep(Duration::from_millis(200));
}

/// CubeCL has a device of its own, which its registry never lets go.
#[cfg(feature = "cubecl")]
#[test]
fn a_process_can_end_while_the_driver_compiles_for_cubecl() {
    if is_child("a_process_can_end_while_the_driver_compiles_for_cubecl") {
        launch_cubecl();
    }
}

/// Launches kernels until the driver compiles one of them again.
#[cfg(feature = "cubecl")]
fn launch_cubecl() {
    use std::hint::black_box;

    use cv_hal::gpu_kernels::cubecl_advanced as kernels;
    use cv_hal::gpu_kernels::cubecl_proto::{tensor_from_slice, tensor_to_slice};

    let device = cubecl::Device::Wgpu(Default::default());
    let ctx = kernels::AdvancedContext::from_device(&device);
    let pixels: Vec<f32> = (0..64 * 64).map(|i| (i % 97) as f32 + 1.0).collect();
    let img = tensor_from_slice(ctx.client(), &pixels, vec![64, 64]).unwrap();
    let mut watch = Watch::default();
    while !watch.is_over() {
        for _ in 0..50 {
            let flow = kernels::lucas_kanade_flow(&ctx, &img, &img, 9).unwrap();
            let smooth = kernels::bilateral_filter(&ctx, &img, 2.0, 9.0).unwrap();
            let normals = kernels::depth_to_normals(&ctx, &img, 60.0, 60.0).unwrap();
            black_box((flow, smooth, normals));
        }
        black_box(tensor_to_slice(ctx.client(), &img).unwrap());
    }
}
