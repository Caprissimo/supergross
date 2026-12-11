use super::{ConstraintVector3, ConstraintVector3Config};
use crate::condensate::Condensate;
use crate::error::Result;
use crate::system::System3D2C;

impl Condensate<System3D2C> {
    /// Sets targets for the mean angular momentum during
    /// [`ground_state()`](#method.ground_state).
    ///
    /// The constrained mean angular momentum is
    ///
    /// $$
    /// \langle\mathbf{L}\rangle = \frac{N_1\langle\mathbf{L}\rangle_1 + N_2\langle\mathbf{L}\rangle_2}{N_1 + N_2},
    /// $$
    ///
    /// where $\langle\mathbf{L}\rangle_j$ is defined by
    /// [`ComponentObservables3D::angular_momentum_axes`](crate::ComponentObservables3D::angular_momentum_axes)
    /// and $N_j$ by [`ComponentObservables3D::norm_sqr`](crate::ComponentObservables3D::norm_sqr).
    /// The constraint adjusts the effective angular velocity
    /// $\boldsymbol{\Omega}\_{\mathrm{eff}}$ in the term
    /// $-\boldsymbol{\Omega}\_{\mathrm{eff}}\cdot\mathbf{L}$ for both components
    /// to drive each constrained angular-momentum component toward its target
    /// during ground-state computation. Configure the target components,
    /// convergence tolerance, and correction parameters with
    /// [`ConstraintVector3Config`]. A `None` target leaves that axis unconstrained.
    /// Calling this again replaces the previous angular-momentum constraint.
    ///
    /// [`ground_state()`](#method.ground_state) returns an error if a
    /// [`rotating frame`](#method.set_rotating_frame) is also set. Returns an
    /// error if the configuration is invalid or, with the `cuda` feature, if
    /// rotation kernel setup fails.
    ///
    /// # Example
    ///
    /// Constrain the y and z components of the mean angular momentum during
    /// ground-state computation, leaving the x component unconstrained.
    ///
    /// ```no_run
    /// use supergross::ConstraintVector3Config;
    /// # use supergross::{Condensate3D2C, CondensateConfig3D2C};
    /// # fn main() -> Result<(), supergross::SuperGrossError> {
    /// # let mut condensate = Condensate3D2C::new(CondensateConfig3D2C {
    /// #     grid_points_log2: (6, 6, 6),
    /// #     lengths: (16.0, 16.0, 16.0),
    /// #     normalization: (1.0, 1.0),
    /// #     mass: (1.0, 1.0),
    /// # })?;
    /// condensate.set_ground_state_angular_momentum(ConstraintVector3Config {
    ///     target: (None, Some(0.2), Some(0.3)),
    ///     tolerance: Some(1.0e-4),
    ///     penalty_strength: 1.0,
    ///     multiplier_rate: 1.0,
    /// })?;
    /// # Ok(())
    /// # }
    /// ```
    pub fn set_ground_state_angular_momentum(
        &mut self,
        config: ConstraintVector3Config,
    ) -> Result<()> {
        config.validate()?;

        #[cfg(feature = "cuda")]
        self.ensure_rotation_kernels()?;

        self.ground_state_constraint =
            Some(ConstraintVector3::new(config, self.imaginary_time));

        Ok(())
    }

    /// Removes the ground-state angular-momentum constraint.
    pub fn clear_ground_state_angular_momentum(&mut self) {
        self.ground_state_constraint = None;
    }

    /// Returns the current effective angular-velocity components
    /// $(\Omega_x, \Omega_y, \Omega_z)$ of the ground-state angular-momentum
    /// constraint, or `None` if no constraint is set.
    ///
    /// The components start at zero and are updated during
    /// [`ground_state()`](#method.ground_state), which resets them at the start
    /// of each call. Unconstrained axes remain at zero.
    pub fn ground_state_effective_omega(&self) -> Option<(f64, f64, f64)> {
        self.ground_state_constraint
            .as_ref()
            .map(|constraint| constraint.effective_multiplier)
    }
}
