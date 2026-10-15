use ndarray::{Array2, Zip};
use ndrustfft::{FftHandler, ndfft_inplace_par, ndifft_inplace_par};
use num_complex::Complex;

use crate::condensate::Condensate;
use crate::error::Result;
use crate::ground_state::{
    GroundStateMethod, ResidualController, ResidualDecision,
};
use crate::numerics::normalize_component;
use crate::system::{Interaction1C, System2D1C, Trap2D};

impl Condensate<System2D1C> {
    pub(crate) fn ground_state_ssf2cpu(&mut self) -> Result<()> {
        Ok(())
    }
}
