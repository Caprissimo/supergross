mod convergence;
mod split_step_fourier_2_cpu;
mod sys_1d1c;
mod sys_1d2c;
mod sys_2d1c;

use crate::error::Result;
use crate::validation::{nonnegative_finite, positive_finite, positive_usize};

pub use convergence::ResidualConvergence;
pub(crate) use convergence::{ResidualController, ResidualDecision};

pub enum GroundStateMethod {
    SplitStepFourier2Cpu {
        dt: f64,
        max_iter: usize,
        convergence: Option<ResidualConvergence>,
    },
}

impl GroundStateMethod {
    pub(crate) fn validate(&self) -> Result<()> {
        match self {
            Self::SplitStepFourier2Cpu {
                dt,
                max_iter,
                convergence,
            } => {
                positive_finite("dt", *dt)?;
                positive_usize("max_iter", *max_iter)?;
                if let Some(convergence) = convergence {
                    positive_finite(
                        "convergence.tolerance",
                        convergence.tolerance,
                    )?;
                    nonnegative_finite(
                        "convergence.check_interval",
                        convergence.check_interval,
                    )?;
                }
            }
        }

        Ok(())
    }
}
