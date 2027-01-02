use std::hint::black_box;
use std::time::Instant;

use criterion::measurement::WallTime;
use criterion::{BenchmarkGroup, BenchmarkId};
#[cfg(feature = "cuda")]
use cudarc::driver::CudaContext;

const CASES_1D_CPU: &[(u32, usize)] =
    &[(8, 500), (9, 500), (10, 200), (11, 100), (12, 100)];
const CASES_2D_CPU: &[(u32, usize)] = &[(7, 20), (8, 10), (9, 10)];
const CASES_3D_CPU: &[(u32, usize)] = &[(5, 20), (6, 10), (7, 10)];

#[cfg(feature = "cuda")]
const CASES_1D_GPU: &[(u32, usize)] =
    &[(8, 500), (9, 500), (10, 200), (11, 100), (12, 100)];
#[cfg(feature = "cuda")]
const CASES_2D_GPU: &[(u32, usize)] = &[(7, 20), (8, 10), (9, 10)];
#[cfg(feature = "cuda")]
const CASES_3D_GPU: &[(u32, usize)] = &[(6, 10), (7, 10), (8, 10)];

pub(super) struct Cases {
    pub(super) d1: &'static [(u32, usize)],
    pub(super) d2: &'static [(u32, usize)],
    pub(super) d3: &'static [(u32, usize)],
}

pub(super) const CPU: Cases = Cases {
    d1: CASES_1D_CPU,
    d2: CASES_2D_CPU,
    d3: CASES_3D_CPU,
};

#[cfg(feature = "cuda")]
pub(super) const GPU: Cases = Cases {
    d1: CASES_1D_GPU,
    d2: CASES_2D_GPU,
    d3: CASES_3D_GPU,
};

fn grid_label(npow: u32, dimensions: usize) -> String {
    vec![(1usize << npow).to_string(); dimensions].join("x")
}

pub(super) fn bench_cases<R, T>(
    group: &mut BenchmarkGroup<'_, WallTime>,
    name: &str,
    dimensions: usize,
    cases: &[(u32, usize)],
    init: impl Fn(u32, usize) -> R,
) where
    R: FnMut() -> T,
{
    for &(npow, iters) in cases {
        let id = BenchmarkId::new(name, grid_label(npow, dimensions));
        let mut routine = None;
        group.bench_function(id, |b| {
            let run = routine.get_or_insert_with(|| init(npow, iters));
            b.iter_custom(|n| {
                let start = Instant::now();
                for _ in 0..n {
                    black_box(run());
                }
                start.elapsed() / iters as u32
            });
        });
    }
}

#[cfg(feature = "cuda")]
pub(super) fn synchronized<T>(mut run: impl FnMut() -> T) -> impl FnMut() {
    let stream = CudaContext::new(0).unwrap().default_stream();
    stream.synchronize().unwrap();
    move || {
        run();
        stream.synchronize().unwrap();
    }
}

macro_rules! bench {
    ($c:ident, $solve:ident, $set_method:ident) => {{
        use crate::{setup, ssf2};
        use criterion::{SamplingMode, Throughput};

        let mut group = $c.benchmark_group(stringify!($solve));
        group.sampling_mode(SamplingMode::Flat);
        group.throughput(Throughput::Elements(1));

        macro_rules! backend {
            ($backend:ident, $method:ident, $cases:expr, $wrap:path) => {{
                macro_rules! case {
                    ($system:literal, $setup:ident, $dim:expr, $grid:expr) => {
                        ssf2::bench_cases(
                            &mut group,
                            concat!(
                                "ssf2/",
                                stringify!($backend),
                                "/",
                                $system
                            ),
                            $dim,
                            $grid,
                            |npow, iters| {
                                let mut condensate = setup::$setup(npow);
                                condensate.$set_method($method(1)).unwrap();
                                condensate.$solve().unwrap();
                                condensate.$set_method($method(iters)).unwrap();
                                $wrap(move || condensate.$solve().unwrap())
                            },
                        );
                    };
                }

                case!("1d1c/basic", setup_1d1c, 1, $cases.d1);
                case!("1d1c/moving", setup_1d1c_moving, 1, $cases.d1);
                case!("1d2c/basic", setup_1d2c, 1, $cases.d1);
                case!("1d2c/moving", setup_1d2c_moving, 1, $cases.d1);
                case!("2d1c/basic", setup_2d1c, 2, $cases.d2);
                case!("2d1c/rotating", setup_2d1c_rotating, 2, $cases.d2);
                case!("2d2c/basic", setup_2d2c, 2, $cases.d2);
                case!("2d2c/rotating", setup_2d2c_rotating, 2, $cases.d2);
                case!("3d1c/basic", setup_3d1c, 3, $cases.d3);
                case!("3d1c/rotating", setup_3d1c_rotating, 3, $cases.d3);
                case!("3d1c/ddi", setup_3d1c_ddi, 3, $cases.d3);
                case!("3d2c/basic", setup_3d2c, 3, $cases.d3);
                case!("3d2c/rotating", setup_3d2c_rotating, 3, $cases.d3);
            }};
        }

        backend!(cpu, ssf2_cpu, ssf2::CPU, std::convert::identity);
        #[cfg(feature = "cuda")]
        backend!(gpu, ssf2_gpu, ssf2::GPU, ssf2::synchronized);
        group.finish();
    }};
}

pub(super) use bench;
