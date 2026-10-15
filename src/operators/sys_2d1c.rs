use ndarray::{Array2, Zip};
use ndrustfft::{ndfft_par, ndifft_inplace_par};
use num_complex::Complex;

use crate::condensate::Condensate;
use crate::system::System2D1C;

impl Condensate<System2D1C> {
    pub(crate) fn apply_gpe_operator_into() {}
}
