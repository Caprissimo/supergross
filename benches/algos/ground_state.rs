use criterion::Criterion;
use supergross::GroundStateMethod;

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

pub fn bench(c: &mut Criterion) {
    super::ssf2::bench!(c, ground_state, set_ground_state_method);
}
