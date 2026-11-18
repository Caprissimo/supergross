use super::{AngularMomentumConstraint, GroundStateConstraint2D};
use crate::condensate::Condensate;
use crate::error::Result;
use crate::system::System2D1C;

impl Condensate<System2D1C> {
    pub fn set_ground_state_angular_momentum(
        &mut self,
        config: AngularMomentumConstraint,
    ) -> Result<()> {
        config.validate()?;

        #[cfg(feature = "cuda")]
        self.ensure_rotation_kernels()?;

        self.ground_state_constraint = Some(GroundStateConstraint2D {
            config,
            omega: 0.0,
            multiplier: 0.0,
            last_update: self.imaginary_time,
        });

        Ok(())
    }
}
