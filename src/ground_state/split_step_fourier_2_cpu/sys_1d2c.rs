use ndarray::{Array1, Zip};
use ndrustfft::{FftHandler, ndfft_inplace_par, ndifft_inplace_par};
use num_complex::Complex;

use crate::condensate::Condensate;
use crate::error::Result;
use crate::ground_state::{
    ResidualController, ResidualConvergence, ResidualDecision,
};
use crate::numerics::normalize_component;
use crate::system::{Interaction2C, System1D2C, Trap1D};

impl Condensate<System1D2C> {
    pub(crate) fn ground_state_ssf2cpu(
        &mut self,
        mut dt: f64,
        max_iter: usize,
        convergence: Option<ResidualConvergence>,
    ) -> Result<()> {
        Ok(())
    }
}
