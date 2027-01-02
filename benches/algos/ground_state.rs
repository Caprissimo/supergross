use std::hint::black_box;
use std::time::Instant;

use criterion::{BenchmarkId, Criterion, SamplingMode, Throughput};
#[cfg(feature = "cuda")]
use cudarc::driver::CudaContext;
use supergross::GroundStateMethod;

use super::setup::{
    setup_1d1c, setup_1d1c_moving, setup_1d2c, setup_1d2c_moving, setup_2d1c,
    setup_2d1c_rotating, setup_2d2c, setup_2d2c_rotating, setup_3d1c,
    setup_3d1c_ddi, setup_3d1c_rotating, setup_3d2c, setup_3d2c_rotating,
};

const CASES_1D: &[(u32, usize)] =
    &[(8, 500), (9, 500), (10, 200), (11, 100), (12, 100)];
const CASES_2D: &[(u32, usize)] = &[(7, 20), (8, 10), (9, 10)];
const CASES_3D_CPU: &[(u32, usize)] = &[(5, 20), (6, 10), (7, 10)];
#[cfg(feature = "cuda")]
const CASES_3D_GPU: &[(u32, usize)] = &[(6, 10), (7, 10), (8, 10)];

fn grid_label(npow: u32, dimensions: usize) -> String {
    vec![(1usize << npow).to_string(); dimensions].join("x")
}

fn ssf2_cpu(max_iter: usize) -> GroundStateMethod {
    GroundStateMethod::SplitStepFourier2Cpu {
        dt: 1.0e-2,
        max_iter,
        convergence: None,
    }
}

#[cfg(feature = "cuda")]
fn ssf2_gpu(max_iter: usize) -> GroundStateMethod {
    GroundStateMethod::SplitStepFourier2Gpu {
        dt: 1.0e-2,
        max_iter,
        convergence: None,
    }
}

macro_rules! run {
    (cpu, $init:ident) => {{
        let mut condensate = $init(ssf2_cpu);
        move || condensate.ground_state().unwrap()
    }};
    (gpu, $init:ident) => {{
        let mut condensate = $init(ssf2_gpu);
        let stream = CudaContext::new(0).unwrap().default_stream();
        stream.synchronize().unwrap();
        move || {
            condensate.ground_state().unwrap();
            stream.synchronize().unwrap();
        }
    }};
}

pub fn bench(c: &mut Criterion) {
    let mut group = c.benchmark_group("ground_state");
    group.sampling_mode(SamplingMode::Flat);
    group.throughput(Throughput::Elements(1));

    macro_rules! bench_ssf2 {
        ($backend:ident, $system:literal, $setup:ident, $dim:expr,
         $cases:expr) => {
            for &(npow, iters) in $cases {
                let name = concat!("ssf2/", stringify!($backend), "/", $system);
                let id = BenchmarkId::new(name, grid_label(npow, $dim));
                let init = |method: fn(usize) -> GroundStateMethod| {
                    let mut condensate = $setup(npow);
                    condensate.set_ground_state_method(method(1)).unwrap();
                    condensate.ground_state().unwrap();
                    condensate.set_ground_state_method(method(iters)).unwrap();
                    condensate
                };
                let mut routine = None;
                group.bench_function(id, |b| {
                    let run =
                        routine.get_or_insert_with(|| run!($backend, init));
                    b.iter_custom(|n| {
                        let start = Instant::now();
                        for _ in 0..n {
                            black_box(run());
                        }
                        start.elapsed() / iters as u32
                    });
                });
            }
        };
    }

    bench_ssf2!(cpu, "1d1c/basic", setup_1d1c, 1, CASES_1D);
    bench_ssf2!(cpu, "1d1c/moving", setup_1d1c_moving, 1, CASES_1D);
    bench_ssf2!(cpu, "1d2c/basic", setup_1d2c, 1, CASES_1D);
    bench_ssf2!(cpu, "1d2c/moving", setup_1d2c_moving, 1, CASES_1D);
    bench_ssf2!(cpu, "2d1c/basic", setup_2d1c, 2, CASES_2D);
    bench_ssf2!(cpu, "2d1c/rotating", setup_2d1c_rotating, 2, CASES_2D);
    bench_ssf2!(cpu, "2d2c/basic", setup_2d2c, 2, CASES_2D);
    bench_ssf2!(cpu, "2d2c/rotating", setup_2d2c_rotating, 2, CASES_2D);
    bench_ssf2!(cpu, "3d1c/basic", setup_3d1c, 3, CASES_3D_CPU);
    bench_ssf2!(cpu, "3d1c/rotating", setup_3d1c_rotating, 3, CASES_3D_CPU);
    bench_ssf2!(cpu, "3d1c/ddi", setup_3d1c_ddi, 3, CASES_3D_CPU);
    bench_ssf2!(cpu, "3d2c/basic", setup_3d2c, 3, CASES_3D_CPU);
    bench_ssf2!(cpu, "3d2c/rotating", setup_3d2c_rotating, 3, CASES_3D_CPU);

    #[cfg(feature = "cuda")]
    {
        bench_ssf2!(gpu, "1d1c/basic", setup_1d1c, 1, CASES_1D);
        bench_ssf2!(gpu, "1d1c/moving", setup_1d1c_moving, 1, CASES_1D);
        bench_ssf2!(gpu, "1d2c/basic", setup_1d2c, 1, CASES_1D);
        bench_ssf2!(gpu, "1d2c/moving", setup_1d2c_moving, 1, CASES_1D);
        bench_ssf2!(gpu, "2d1c/basic", setup_2d1c, 2, CASES_2D);
        bench_ssf2!(gpu, "2d1c/rotating", setup_2d1c_rotating, 2, CASES_2D);
        bench_ssf2!(gpu, "2d2c/basic", setup_2d2c, 2, CASES_2D);
        bench_ssf2!(gpu, "2d2c/rotating", setup_2d2c_rotating, 2, CASES_2D);
        bench_ssf2!(gpu, "3d1c/basic", setup_3d1c, 3, CASES_3D_GPU);
        bench_ssf2!(gpu, "3d1c/rotating", setup_3d1c_rotating, 3, CASES_3D_GPU);
        bench_ssf2!(gpu, "3d1c/ddi", setup_3d1c_ddi, 3, CASES_3D_GPU);
        bench_ssf2!(gpu, "3d2c/basic", setup_3d2c, 3, CASES_3D_GPU);
        bench_ssf2!(gpu, "3d2c/rotating", setup_3d2c_rotating, 3, CASES_3D_GPU);
    }

    group.finish();
}
