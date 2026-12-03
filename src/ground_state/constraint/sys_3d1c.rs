use super::{ConstraintVector3, ConstraintVector3Config};
use crate::condensate::Condensate;
use crate::error::Result;
use crate::system::System3D1C;

impl Condensate<System3D1C> {
    /// Sets targets for the mean angular momentum during
    /// [`ground_state()`](#method.ground_state).
    ///
    /// The angular-momentum components are defined by
    /// [`Observables3D1C::angular_momentum_axes`](crate::Observables3D1C::angular_momentum_axes).
    /// The constraint adjusts the effective angular velocity
    /// $\boldsymbol{\Omega}\_{\mathrm{eff}}$ in the term
    /// $-\boldsymbol{\Omega}\_{\mathrm{eff}}\cdot\mathbf{L}$ to drive each
    /// constrained component toward its target during ground-state computation.
    /// Configure the target components, convergence tolerance, and correction
    /// parameters with [`ConstraintVector3Config`]. A `None` target leaves that
    /// axis unconstrained. Calling this again replaces the previous
    /// angular-momentum constraint.
    ///
    /// [`ground_state()`](#method.ground_state) returns an error if a
    /// [`rotating frame`](#method.set_rotating_frame) is also set. Returns an
    /// error if the configuration is invalid or, with the `cuda` feature, if
    /// rotation kernel setup fails.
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
