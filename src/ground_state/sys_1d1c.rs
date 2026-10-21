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
        #[allow(unreachable_patterns)]
        match &method {
            GroundStateMethod::SplitStepFourier2Cpu { .. } => {}
            #[cfg(feature = "cuda")]
            GroundStateMethod::SplitStepFourier2Gpu { .. } => {}
            _ => return Err(SupergrossError::UnsupportedGroundStateMethod),
        }

        method.validate()?;
        self.ground_state_method = Some(method);

        Ok(())
    }

    pub fn ground_state(&mut self) -> Result<()> {
        let method = self
            .ground_state_method
            .as_ref()
            .ok_or(SupergrossError::GroundStateMethodNotSet)?;

        normalize_component(
            &mut self.comps.c1.psi,
            self.grid.x.spacing,
            self.comps.c1.normalization,
        )?;

        #[allow(unreachable_patterns)]
        match method {
            GroundStateMethod::SplitStepFourier2Cpu {
                dt,
                max_iter,
                convergence,
            } => {
                self.ground_state_ssf2cpu(*dt, *max_iter, *convergence)?;
            }
            #[cfg(feature = "cuda")]
            GroundStateMethod::SplitStepFourier2Gpu {
                dt,
                max_iter,
                convergence,
            } => {
                self.ground_state_ssf2gpu(*dt, *max_iter, *convergence)?;
            }
            _ => unreachable!(
                "unsupported ground-state method stored for System1D1C"
            ),
        }

        Ok(())
    }
}
