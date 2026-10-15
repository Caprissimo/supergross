use crate::condensate::Condensate;
use crate::error::{Result, SupergrossError};
use crate::ground_state::GroundStateMethod;
use crate::numerics::normalize_component;
use crate::system::System1D1C;
use crate::validation::{nonnegative_finite, positive_finite, positive_usize};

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
