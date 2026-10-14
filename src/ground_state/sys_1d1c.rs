use crate::condensate::Condensate;
use crate::error::{Result, SupergrossError};
use crate::ground_state::GroundStateMethod;
use crate::numerics::normalize_component;
use crate::system::System1D1C;

impl Condensate<System1D1C> {
    pub fn set_ground_state_method(
        &mut self,
        method: GroundStateMethod,
    ) -> Result<()> {
        match &method {
            GroundStateMethod::SplitStepFourier2Cpu {
                dt,
                max_iter,
                convergence,
            } => {
                if !dt.is_finite() || *dt <= 0.0 {
                    return Err(SupergrossError::InvalidArgument {
                        name: "dt",
                        reason: "must be finite and positive",
                    });
                }
                if *max_iter == 0 {
                    return Err(SupergrossError::InvalidArgument {
                        name: "max_iter",
                        reason: "must be positive",
                    });
                }
                if let Some(convergence) = convergence {
                    if !convergence.tolerance.is_finite()
                        || convergence.tolerance <= 0.0
                    {
                        return Err(SupergrossError::InvalidArgument {
                            name: "convergence.tolerance",
                            reason: "must be finite and positive",
                        });
                    }
                    if !convergence.check_interval.is_finite()
                        || convergence.check_interval < 0.0
                    {
                        return Err(SupergrossError::InvalidArgument {
                            name: "convergence.check_interval",
                            reason: "must be finite and nonnegative",
                        });
                    }
                }
            }
        }
        self.ground_state_method = Some(method);

        Ok(())
    }

    pub fn ground_state(&mut self) -> Result<()> {
        let method = self
            .ground_state_method
            .as_ref()
            .ok_or(SupergrossError::GroundStateMethodNotSet)?;

        normalize_component(
            &mut self.comps.psi,
            self.grid.x.spacing,
            self.comps.normalization,
        )?;

        match method {
            GroundStateMethod::SplitStepFourier2Cpu { .. } => {
                self.ground_state_ssf2cpu()?;
            }
        }

        Ok(())
    }
}
