use super::{Constraint, ConstraintScalar};
use crate::condensate::Condensate;
use crate::error::Result;
use crate::system::System1D1C;

impl Condensate<System1D1C> {
    pub fn set_ground_state_momentum(
        &mut self,
        config: Constraint,
    ) -> Result<()> {
        config.validate()?;
        self.ground_state_constraint =
            Some(ConstraintScalar::new(config, self.imaginary_time));

        Ok(())
    }

    pub fn clear_ground_state_momentum(&mut self) {
        self.ground_state_constraint = None;
    }

    pub fn ground_state_effective_velocity(&self) -> Option<f64> {
        self.ground_state_constraint
            .as_ref()
            .map(|constraint| constraint.effective_multiplier)
    }
}
