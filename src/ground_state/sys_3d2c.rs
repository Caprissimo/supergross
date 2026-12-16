use crate::condensate::Condensate;
use crate::error::{Result, SuperGrossError};
use crate::ground_state::{ConvergenceStatus, GroundStateMethod};
use crate::system::System3D2C;

impl Condensate<System3D2C> {
    /// Selects the method for subsequent [`ground_state()`](#method.ground_state)
    /// calls.
    ///
    /// No method is selected by default. Calling this again replaces the
    /// previous method. See [`GroundStateMethod`] for the available algorithms
    /// and their parameters.
    ///
    /// Returns an error if the method is unsupported for this system or its
    /// parameters are invalid.
    ///
    /// # Example
    ///
    /// Use the second-order split-step Fourier method on the CPU with adaptive
    /// residual convergence.
    ///
    /// ```no_run
    /// use supergross::{AdaptiveResidualConvergence, GroundStateMethod};
    /// # use supergross::{Condensate3D2C, CondensateConfig3D2C};
    /// # fn main() -> Result<(), supergross::SuperGrossError> {
    /// # let mut condensate = Condensate3D2C::new(CondensateConfig3D2C {
    /// #     grid_points_log2: (6, 6, 6),
    /// #     lengths: (16.0, 16.0, 16.0),
    /// #     normalization: (1.0, 1.0),
    /// #     mass: (1.0, 1.0),
    /// # })?;
    /// let dt = 1.0e-2;
    /// let convergence = Some(AdaptiveResidualConvergence {
    ///     tolerance: 1.0e-4,
    ///     check_interval: 10.0 * dt,
    ///     history_size: 32,
    ///     step_reduction_factor: 0.5,
    ///     max_relative_variation: 1.0e-6,
    ///     floor_margin: 1.25,
    /// });
    /// let method = GroundStateMethod::SplitStepFourier2Cpu {
    ///     dt,
    ///     max_iter: 1000,
    ///     convergence,
    /// };
    /// condensate.set_ground_state_method(method)?;
    /// # Ok(())
    /// # }
    /// ```
    pub fn set_ground_state_method(
        &mut self,
        method: GroundStateMethod,
    ) -> Result<()> {
        #[allow(unreachable_patterns)]
        match &method {
            GroundStateMethod::SplitStepFourier2Cpu { .. } => {}
            #[cfg(feature = "cuda")]
            GroundStateMethod::SplitStepFourier2Gpu { .. } => {}
            _ => return Err(SuperGrossError::UnsupportedGroundStateMethod),
        }

        method.validate()?;
        self.ground_state_method = Some(method);

        Ok(())
    }

    /// Attempts to find the ground state of the Gross-Pitaevskii equations from
    /// the current order parameters using the [`GroundStateMethod`] selected with
    /// [`set_ground_state_method()`](#method.set_ground_state_method).
    ///
    /// Updates the order parameters in place and returns a [`ConvergenceStatus`]
    /// indicating whether the enabled convergence criteria were satisfied.
    ///
    /// Returns an error if no method is set, a ground-state angular-momentum
    /// constraint is combined with a rotating frame, or computation fails.
    pub fn ground_state(&mut self) -> Result<ConvergenceStatus> {
        if self.ground_state_constraint.is_some() && self.frame.is_some() {
            return Err(SuperGrossError::GroundStateConstraintWithFrame);
        }

        let method = self
            .ground_state_method
            .as_ref()
            .ok_or(SuperGrossError::GroundStateMethodNotSet)?;

        #[allow(unreachable_patterns)]
        match *method {
            GroundStateMethod::SplitStepFourier2Cpu {
                dt,
                max_iter,
                convergence,
            } => rayon::scope(|_| {
                self.ground_state_ssf2cpu(dt, max_iter, convergence)
            }),
            #[cfg(feature = "cuda")]
            GroundStateMethod::SplitStepFourier2Gpu {
                dt,
                max_iter,
                convergence,
            } => self.ground_state_ssf2gpu(dt, max_iter, convergence),
            _ => unreachable!(
                "unsupported ground-state method stored for System3D2C"
            ),
        }
    }
}
