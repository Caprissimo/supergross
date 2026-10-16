use crate::condensate::Condensate;
use crate::error::{Result, SupergrossError};
use crate::ground_state::GroundStateMethod;
use crate::numerics::normalize_component;
use crate::system::System1D2C;

impl Condensate<System1D2C> {
    pub fn set_ground_state_method(
        &mut self,
        method: GroundStateMethod,
    ) -> Result<()> {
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
        normalize_component(
            &mut self.comps.c2.psi,
            self.grid.x.spacing,
            self.comps.c2.normalization,
        )?;

        match method {
            GroundStateMethod::SplitStepFourier2Cpu {
                dt,
                max_iter,
                convergence,
            } => {
                self.ground_state_ssf2cpu(*dt, *max_iter, *convergence)?;
            }
        }

        Ok(())
    }
}
