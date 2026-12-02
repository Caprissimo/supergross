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
pub enum EvolveMethod {
    SplitStepFourier2Cpu {
        dt: f64,
        num_iter: usize,
    },
    #[cfg(feature = "cuda")]
    SplitStepFourier2Gpu {
        dt: f64,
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
