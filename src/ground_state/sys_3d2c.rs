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

    /// Attempts to find the ground state of the Gross–Pitaevskii equations from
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
        match method {
            GroundStateMethod::SplitStepFourier2Cpu {
                dt,
                max_iter,
                convergence,
            } => self.ground_state_ssf2cpu(*dt, *max_iter, *convergence),
            #[cfg(feature = "cuda")]
            GroundStateMethod::SplitStepFourier2Gpu {
                dt,
                max_iter,
                convergence,
            } => self.ground_state_ssf2gpu(*dt, *max_iter, *convergence),
            _ => unreachable!(
                "unsupported ground-state method stored for System3D2C"
            ),
        }
    }
}
