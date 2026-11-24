use crate::condensate::Condensate;
use crate::error::{Result, SupergrossError};
use crate::evolve::EvolveMethod;
use crate::system::System1D1C;

impl Condensate<System1D1C> {
    pub fn set_evolve_method(&mut self, method: EvolveMethod) -> Result<()> {
        #[allow(unreachable_patterns)]
        match &method {
            EvolveMethod::SplitStepFourier2Cpu { .. } => {}
            #[cfg(feature = "cuda")]
            EvolveMethod::SplitStepFourier2Gpu { .. } => {}
            _ => return Err(SupergrossError::UnsupportedEvolveMethod),
        }

        method.validate()?;
        self.evolve_method = Some(method);

        Ok(())
    }

    pub fn evolve(&mut self) -> Result<()> {
        let method = self
            .evolve_method
            .as_ref()
            .ok_or(SupergrossError::EvolveMethodNotSet)?;

        #[allow(unreachable_patterns)]
        match method {
            EvolveMethod::SplitStepFourier2Cpu { dt, num_iter } => {
                self.evolve_ssf2cpu(*dt, *num_iter)
            }
            #[cfg(feature = "cuda")]
            EvolveMethod::SplitStepFourier2Gpu { dt, num_iter } => {
                self.evolve_ssf2gpu(*dt, *num_iter)
            }
            _ => unreachable!(
                "unsupported evolution method stored for System1D1C"
            ),
        }
    }
}
