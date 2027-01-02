use criterion::Criterion;
use supergross::EvolveMethod;

fn ssf2_cpu(num_iter: usize) -> EvolveMethod {
    EvolveMethod::SplitStepFourier2Cpu {
        dt: 1.0e-2,
        num_iter,
    }
}

#[cfg(feature = "cuda")]
fn ssf2_gpu(num_iter: usize) -> EvolveMethod {
    EvolveMethod::SplitStepFourier2Gpu {
        dt: 1.0e-2,
        num_iter,
    }
}

pub fn bench(c: &mut Criterion) {
    super::ssf2::bench!(c, evolve, set_evolve_method);
}
