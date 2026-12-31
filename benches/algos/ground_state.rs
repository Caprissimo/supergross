use criterion::{BatchSize, BenchmarkId, Criterion, SamplingMode, Throughput};
#[cfg(feature = "cuda")]
use cudarc::driver::CudaContext;
use supergross::GroundStateMethod;

use super::setup::{
    setup_1d1c, setup_1d2c, setup_2d1c, setup_2d2c, setup_3d1c, setup_3d1c_ddi,
    setup_3d2c,
};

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
    (cpu, $b:ident, $setup:ident, $npow:ident, $iters:expr) => {
        $b.iter_batched_ref(
            || {
                let mut condensate = $setup($npow, |_| {});
                condensate
                    .set_ground_state_method(ssf2_cpu($iters))
                    .unwrap();
                condensate
            },
            |condensate| condensate.ground_state().unwrap(),
            BatchSize::PerIteration,
        );
    };
    (gpu, $b:ident, $setup:ident, $npow:ident, $iters:expr) => {
        let stream = CudaContext::new(0).unwrap().default_stream();
        $b.iter_batched_ref(
            || {
                let mut condensate = $setup($npow, |condensate| {
                    // Compile kernels outside of measurements
                    condensate.set_ground_state_method(ssf2_gpu(1)).unwrap();
                    condensate.ground_state().unwrap();
                    condensate.set_imaginary_time(0.0);
                });
                condensate
                    .set_ground_state_method(ssf2_gpu($iters))
                    .unwrap();
                stream.synchronize().unwrap();
                condensate
            },
            |condensate| {
                condensate.ground_state().unwrap();
                stream.synchronize().unwrap();
            },
            BatchSize::PerIteration,
        );
    };
}

pub fn bench(c: &mut Criterion) {
    let mut group = c.benchmark_group("ground_state");
    group.sampling_mode(SamplingMode::Flat);

    macro_rules! bench_ssf2 {
        ($backend:ident, $system:literal, $setup:ident, $dim:expr,
         $iters:expr, $powers:expr) => {
            group.throughput(Throughput::Elements($iters as u64));
            for npow in $powers {
                let name = concat!("ssf2/", stringify!($backend), "/", $system);
                let id = BenchmarkId::new(name, grid_label(npow, $dim));
                group.bench_function(id, |b| {
                    run!($backend, b, $setup, npow, $iters);
                });
            }
        };
    }

    bench_ssf2!(cpu, "1d1c/basic", setup_1d1c, 1, 500, 8..=12);
    bench_ssf2!(cpu, "1d2c/basic", setup_1d2c, 1, 500, 8..=12);
    bench_ssf2!(cpu, "2d1c/basic", setup_2d1c, 2, 50, 7..=9);
    bench_ssf2!(cpu, "2d2c/basic", setup_2d2c, 2, 50, 7..=9);
    bench_ssf2!(cpu, "3d1c/basic", setup_3d1c, 3, 20, 5..=7);
    bench_ssf2!(cpu, "3d1c/ddi", setup_3d1c_ddi, 3, 20, 5..=7);
    bench_ssf2!(cpu, "3d2c/basic", setup_3d2c, 3, 20, 5..=7);

    #[cfg(feature = "cuda")]
    {
        bench_ssf2!(gpu, "1d1c/basic", setup_1d1c, 1, 500, 8..=12);
        bench_ssf2!(gpu, "1d2c/basic", setup_1d2c, 1, 500, 8..=12);
        bench_ssf2!(gpu, "2d1c/basic", setup_2d1c, 2, 50, 7..=9);
        bench_ssf2!(gpu, "2d2c/basic", setup_2d2c, 2, 50, 7..=9);
        bench_ssf2!(gpu, "3d1c/basic", setup_3d1c, 3, 20, 6..=8);
        bench_ssf2!(gpu, "3d1c/ddi", setup_3d1c_ddi, 3, 20, 6..=8);
        bench_ssf2!(gpu, "3d2c/basic", setup_3d2c, 3, 20, 6..=8);
    }

    group.finish();
}
