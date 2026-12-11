use super::{ConstraintScalar, ConstraintScalarConfig};
use crate::condensate::Condensate;
use crate::error::Result;
use crate::system::System1D2C;

impl Condensate<System1D2C> {
    /// Sets a target for the mean momentum during [`ground_state()`](#method.ground_state).
    ///
    /// The constrained mean momentum is
    ///
    /// $$
    /// \langle p\rangle = \frac{N_1\langle p\rangle_1 + N_2\langle p\rangle_2}{N_1 + N_2},
    /// $$
    ///
    /// where $\langle p\rangle_j$ is defined by
    /// [`ComponentObservables1D::momentum`](crate::ComponentObservables1D::momentum)
    /// and $N_j$ by [`ComponentObservables1D::norm_sqr`](crate::ComponentObservables1D::norm_sqr).
    /// The constraint adjusts the effective velocity $v_{\mathrm{eff}}$ in the
    /// term $-v_{\mathrm{eff}}(-i\partial_x)$ for both components to drive the
    /// mean momentum toward the target during ground-state computation.
    /// Configure the target, convergence tolerance, and correction parameters
    /// with [`ConstraintScalarConfig`]. Calling this again replaces the previous
    /// momentum constraint.
    ///
    /// [`ground_state()`](#method.ground_state) returns an error if a
    /// [`moving frame`](#method.set_moving_frame) is also set. Returns an error
    /// if the configuration is invalid.
    ///
    /// # Example
    ///
    /// Set a target for the mean momentum during ground-state computation.
    ///
    /// ```no_run
    /// use supergross::ConstraintScalarConfig;
    /// # use supergross::{Condensate1D2C, CondensateConfig1D2C};
    /// # fn main() -> Result<(), supergross::SuperGrossError> {
    /// # let mut condensate = Condensate1D2C::new(CondensateConfig1D2C {
    /// #     grid_points_log2: 6,
    /// #     length: 16.0,
    /// #     normalization: (1.0, 1.0),
    /// #     mass: (1.0, 1.0),
    /// # })?;
    /// condensate.set_ground_state_momentum(ConstraintScalarConfig {
    ///     target: 0.3,
    ///     tolerance: Some(1.0e-4),
    ///     penalty_strength: 1.0,
    ///     multiplier_rate: 1.0,
    /// })?;
    /// # Ok(())
    /// # }
    /// ```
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
