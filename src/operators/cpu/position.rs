use ndarray::{Array, Dimension, Zip};
use num_complex::Complex;

pub(crate) fn apply_position_step_1c<D: Dimension>(
    psi: &mut Array<Complex<f64>, D>,
    workspace: &Array<Complex<f64>, D>,
) {
    Zip::from(psi).and(workspace).par_for_each(|psi, op| {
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
        .par_for_each(|psi1, psi2, op| {
            *psi1 *= op.re;
            *psi2 *= op.im;
        });
}
