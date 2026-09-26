use crate::condensate::Condensate;
use crate::error::{Result, SupergrossError};
use crate::ground_state::GroundStateMethod;
use crate::system::System1D1C;

impl Condensate<System1D1C> {
    pub fn set_ground_state_method(&mut self, method: GroundStateMethod) {
        self.ground_state_method = Some(method);
    }

    pub fn ground_state(&mut self) -> Result<()> {
        let method = self
            .ground_state_method
            .as_ref()
            .ok_or(SupergrossError::GroundStateMethodNotSet)?;

        match method {
            GroundStateMethod::SplitStepFourier2Cpu { dt, max_iter } => {
                self.ground_state_ssf2cpu(*dt, *max_iter);
            }
        }

        Ok(())
    }
}
