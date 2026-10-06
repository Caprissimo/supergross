mod convergence;
mod split_step_fourier_2_cpu;
mod sys_1d1c;

pub use convergence::ResidualConvergence;
pub(crate) use convergence::{ResidualController, ResidualDecision};

pub enum GroundStateMethod {
    SplitStepFourier2Cpu {
        dt: f64,
        max_iter: usize,
        convergence: Option<ResidualConvergence>,
    },
}
