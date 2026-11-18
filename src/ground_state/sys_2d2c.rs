use crate::condensate::Condensate;
use crate::error::{Result, SupergrossError};
use crate::ground_state::{ConvergenceStatus, GroundStateMethod};
use crate::system::System2D2C;

impl Condensate<System2D2C> {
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

    pub fn ground_state(&mut self) -> Result<ConvergenceStatus> {
        if self.ground_state_constraint.is_some() && self.frame.is_some() {
            return Err(SupergrossError::GroundStateConstraintWithFrame);
        }

        let method = self
            .ground_state_method
            .as_ref()
            .ok_or(SupergrossError::GroundStateMethodNotSet)?;

        #[allow(unreachable_patterns)]
        match method {
            GroundStateMethod::SplitStepFourier2Cpu {
                dt,
                max_iter,
                convergence,
            } => self.ground_state_ssf2cpu(*dt, *max_iter, *convergence),
            #[cfg(feature = "cuda")]
            GroundStateMethod::SplitStepFourier2Gpu {
                dt,
                max_iter,
                convergence,
            } => self.ground_state_ssf2gpu(*dt, *max_iter, *convergence),
            _ => unreachable!(
                "unsupported ground-state method stored for System2D2C"
            ),
        }
    }
}
