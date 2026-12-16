use ndarray::parallel::prelude::*;
use ndarray::{Array, Dimension, Zip};
use num_complex::Complex;

use crate::numerics::MIN_PAR_LEN;

pub(crate) fn apply_position_step_1c<D: Dimension>(
    psi: &mut Array<Complex<f64>, D>,
    workspace: &Array<Complex<f64>, D>,
) {
    Zip::from(psi)
        .and(workspace)
        .into_par_iter()
        .with_min_len(MIN_PAR_LEN)
        .for_each(|(psi, op)| {
            *psi *= op.re;
        });
}

// The space-step operators for components 1 and 2 are stored in the real
// and imaginary fields of workspace, respectively.
pub(crate) fn apply_position_step_2c<D: Dimension>(
    psi1: &mut Array<Complex<f64>, D>,
    psi2: &mut Array<Complex<f64>, D>,
    workspace: &Array<Complex<f64>, D>,
) {
    Zip::from(psi1)
        .and(psi2)
        .and(workspace)
        .into_par_iter()
        .with_min_len(MIN_PAR_LEN)
        .for_each(|(psi1, psi2, op)| {
            *psi1 *= op.re;
            *psi2 *= op.im;
        });
}
