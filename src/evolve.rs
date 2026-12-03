mod split_step_fourier_2_cpu;
#[cfg(feature = "cuda")]
mod split_step_fourier_2_gpu;
mod sys_1d1c;
mod sys_1d2c;
mod sys_2d1c;
mod sys_2d2c;
mod sys_3d1c;
mod sys_3d2c;

use crate::error::Result;
use crate::validation::{positive_finite, positive_usize};

#[non_exhaustive]
/// Algorithm and parameters for real-time evolution using the Gross-Pitaevskii equation.
///
/// Pass a method to `set_evolve_method()` before calling `evolve()` on a
/// condensate.
pub enum EvolveMethod {
    /// Second-order split-step Fourier real-time propagation on the CPU.
    SplitStepFourier2Cpu {
        /// Real-time step size. Must be finite and positive.
        dt: f64,
        /// Number of steps per `evolve()` call. Must be positive.
        num_iter: usize,
    },
    #[cfg(feature = "cuda")]
    /// Second-order split-step Fourier real-time propagation on the GPU.
    SplitStepFourier2Gpu {
        /// Real-time step size. Must be finite and positive.
        dt: f64,
        /// Number of steps per `evolve()` call. Must be positive.
        num_iter: usize,
    },
}

impl EvolveMethod {
    pub(crate) fn validate(&self) -> Result<()> {
        let (dt, num_iter) = match self {
            Self::SplitStepFourier2Cpu { dt, num_iter } => (dt, num_iter),
            #[cfg(feature = "cuda")]
            Self::SplitStepFourier2Gpu { dt, num_iter } => (dt, num_iter),
        };
        positive_finite("dt", *dt)?;
        positive_usize("num_iter", *num_iter)
    }
}
