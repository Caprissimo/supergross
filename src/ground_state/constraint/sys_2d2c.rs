use super::{ConstraintScalar, ConstraintScalarConfig};
use crate::condensate::Condensate;
use crate::error::Result;
use crate::system::System2D2C;

impl Condensate<System2D2C> {
    /// Sets a target for the mean angular momentum about $z$ during
    /// [`ground_state()`](#method.ground_state).
    ///
    /// The constrained mean angular momentum is
    ///
    /// $$
    /// \langle L_z\rangle = \frac{N_1\langle L_z\rangle_1 + N_2\langle L_z\rangle_2}{N_1 + N_2},
    /// $$
    ///
    /// where $\langle L_z\rangle_j$ is defined by
    /// [`ComponentObservables2D::angular_momentum`](crate::ComponentObservables2D::angular_momentum)
    /// and $N_j$ by [`ComponentObservables2D::norm_sqr`](crate::ComponentObservables2D::norm_sqr).
    /// The constraint adjusts the effective angular velocity
    /// $\Omega_{\mathrm{eff}}$ in the term $-\Omega_{\mathrm{eff}}L_z$ for both
    /// components to drive the mean angular momentum toward the target during
    /// ground-state computation. Configure the target, convergence tolerance,
    /// and correction parameters with [`ConstraintScalarConfig`]. Calling this
    /// again replaces the previous angular-momentum constraint.
    ///
    /// [`ground_state()`](#method.ground_state) returns an error if a
    /// [`rotating frame`](#method.set_rotating_frame) is also set. Returns an
    /// error if the configuration is invalid or, with the `cuda` feature, if
    /// rotation kernel setup fails.
    pub fn set_ground_state_angular_momentum(
        &mut self,
        config: ConstraintScalarConfig,
    ) -> Result<()> {
        config.validate()?;

        #[cfg(feature = "cuda")]
        self.ensure_rotation_kernels()?;

        self.ground_state_constraint =
            Some(ConstraintScalar::new(config, self.imaginary_time));

        Ok(())
    }

    /// Removes the ground-state angular-momentum constraint.
    pub fn clear_ground_state_angular_momentum(&mut self) {
        self.ground_state_constraint = None;
    }

    /// Returns the current effective angular velocity of the ground-state
    /// angular-momentum constraint, or `None` if no constraint is set.
    ///
    /// The angular velocity starts at zero and is updated during
    /// [`ground_state()`](#method.ground_state), which resets it at the start of
    /// each call.
    pub fn ground_state_effective_omega(&self) -> Option<f64> {
        self.ground_state_constraint
            .as_ref()
            .map(|constraint| constraint.effective_multiplier)
    }
}
