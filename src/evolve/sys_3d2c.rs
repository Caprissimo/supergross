use crate::condensate::Condensate;
use crate::error::{Result, SuperGrossError};
use crate::evolve::EvolveMethod;
use crate::system::System3D2C;

impl Condensate<System3D2C> {
    /// Selects the method for subsequent [`evolve()`](#method.evolve) calls.
    ///
    /// No method is selected by default. Calling this again replaces the
    /// previous method. See [`EvolveMethod`] for the available algorithms and
    /// their parameters.
    ///
    /// Returns an error if the method is unsupported for this system or its
    /// parameters are invalid.
    pub fn set_evolve_method(&mut self, method: EvolveMethod) -> Result<()> {
        #[allow(unreachable_patterns)]
        match &method {
            EvolveMethod::SplitStepFourier2Cpu { .. } => {}
            #[cfg(feature = "cuda")]
            EvolveMethod::SplitStepFourier2Gpu { .. } => {}
            _ => return Err(SuperGrossError::UnsupportedEvolveMethod),
        }

        method.validate()?;
        self.evolve_method = Some(method);

        Ok(())
    }

    /// Propagates the current order parameters $\psi_j(\mathbf{r})$ in real time
    /// according to the Gross–Pitaevskii equations, using the [`EvolveMethod`]
    /// selected with [`set_evolve_method()`](#method.set_evolve_method).
    ///
    /// Starts at the current [`real_time()`](#method.real_time) and advances it
    /// as the order parameters evolve. Use [`set_real_time()`](#method.set_real_time)
    /// to change the starting time.
    ///
    /// Returns an error if no method is set or evolution fails.
    pub fn evolve(&mut self) -> Result<()> {
        let method = self
            .evolve_method
            .as_ref()
            .ok_or(SuperGrossError::EvolveMethodNotSet)?;

        #[allow(unreachable_patterns)]
        match method {
            EvolveMethod::SplitStepFourier2Cpu { dt, num_iter } => {
                self.evolve_ssf2cpu(*dt, *num_iter)
            }
            #[cfg(feature = "cuda")]
            EvolveMethod::SplitStepFourier2Gpu { dt, num_iter } => {
                self.evolve_ssf2gpu(*dt, *num_iter)
            }
            _ => {
                unreachable!("unsupported evolve method stored for System3D2C")
            }
        }
    }
}
