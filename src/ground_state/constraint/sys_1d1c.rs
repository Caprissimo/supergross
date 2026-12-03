use super::{ConstraintScalar, ConstraintScalarConfig};
use crate::condensate::Condensate;
use crate::error::Result;
use crate::system::System1D1C;

impl Condensate<System1D1C> {
    /// Sets a target for the mean momentum during [`ground_state()`](#method.ground_state).
    ///
    /// The mean momentum is defined by [`Observables1D1C::momentum`](crate::Observables1D1C::momentum).
    /// The constraint adjusts the effective velocity $v_{\mathrm{eff}}$ in the
    /// term $-v_{\mathrm{eff}}(-i\partial_x)$ to drive the mean momentum toward
    /// the target during ground-state computation.
    /// Configure the target, convergence tolerance, and correction parameters
    /// with [`ConstraintScalarConfig`]. Calling this again replaces the previous
    /// momentum constraint.
    ///
    /// [`ground_state()`](#method.ground_state) returns an error if a
    /// [`moving frame`](#method.set_moving_frame) is also set. Returns an error
    /// if the configuration is invalid.
    pub fn set_ground_state_momentum(
        &mut self,
        config: ConstraintScalarConfig,
    ) -> Result<()> {
        config.validate()?;
        self.ground_state_constraint =
            Some(ConstraintScalar::new(config, self.imaginary_time));

        Ok(())
    }

    /// Removes the ground-state momentum constraint.
    pub fn clear_ground_state_momentum(&mut self) {
        self.ground_state_constraint = None;
    }

    /// Returns the current effective velocity of the ground-state momentum
    /// constraint, or `None` if no constraint is set.
    ///
    /// The velocity starts at zero and is updated during
    /// [`ground_state()`](#method.ground_state), which resets it at the start of
    /// each call.
    pub fn ground_state_effective_velocity(&self) -> Option<f64> {
        self.ground_state_constraint
            .as_ref()
            .map(|constraint| constraint.effective_multiplier)
    }
}
