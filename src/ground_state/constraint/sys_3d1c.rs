use super::{Constraint3D, ConstraintVector3};
use crate::condensate::Condensate;
use crate::error::Result;
use crate::system::System3D1C;

impl Condensate<System3D1C> {
    pub fn set_ground_state_angular_momentum(
        &mut self,
        config: Constraint3D,
    ) -> Result<()> {
        config.validate()?;

        #[cfg(feature = "cuda")]
        self.ensure_rotation_kernels()?;

        self.ground_state_constraint =
            Some(ConstraintVector3::new(config, self.imaginary_time));

        Ok(())
    }

    pub fn clear_ground_state_angular_momentum(&mut self) {
        self.ground_state_constraint = None;
    }

    pub fn ground_state_effective_omega(&self) -> Option<(f64, f64, f64)> {
        self.ground_state_constraint
            .as_ref()
            .map(|constraint| constraint.effective_multiplier)
    }
}
