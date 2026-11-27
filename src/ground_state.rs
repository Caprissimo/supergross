mod constraint;
mod convergence;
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
use crate::validation::{nonnegative_finite, positive_finite, positive_usize};

pub use constraint::{Constraint, Constraint3D};
pub(crate) use constraint::{ConstraintScalar, ConstraintVector3};
pub use convergence::ResidualConvergence;
pub(crate) use convergence::{ResidualController, residual_satisfied};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ConvergenceStatus {
    Converged,
    NotConverged,
    NotChecked,
}

pub enum GroundStateMethod {
    SplitStepFourier2Cpu {
        dt: f64,
        max_iter: usize,
        convergence: Option<ResidualConvergence>,
    },
    #[cfg(feature = "cuda")]
    SplitStepFourier2Gpu {
        dt: f64,
        max_iter: usize,
        convergence: Option<ResidualConvergence>,
    },
}

impl GroundStateMethod {
    pub(crate) fn validate(&self) -> Result<()> {
        let (dt, max_iter, convergence) = match self {
            Self::SplitStepFourier2Cpu {
                dt,
                max_iter,
                convergence,
            } => (dt, max_iter, convergence),
            #[cfg(feature = "cuda")]
            Self::SplitStepFourier2Gpu {
                dt,
                max_iter,
                convergence,
            } => (dt, max_iter, convergence),
        };
        positive_finite("dt", *dt)?;
        positive_usize("max_iter", *max_iter)?;
        if let Some(convergence) = convergence {
            positive_finite("convergence.tolerance", convergence.tolerance)?;
            nonnegative_finite(
                "convergence.check_interval",
                convergence.check_interval,
            )?;
        }

        Ok(())
    }
}
