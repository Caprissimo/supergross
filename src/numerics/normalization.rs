use ndarray::parallel::prelude::*;
use ndarray::{Array, Dimension};
use num_complex::Complex;

pub(crate) fn component_norm<D>(
    psi: &Array<Complex<f64>, D>,
    measure: f64,
) -> f64
where
    D: Dimension,
{
    measure * psi.par_iter().map(|psi_i| psi_i.norm_sqr()).sum::<f64>()
}

pub(crate) fn normalize_component<D>(
    psi: &mut Array<Complex<f64>, D>,
    measure: f64,
    norm: f64,
) where
    D: Dimension,
{
    let current_norm = component_norm(psi, measure);
    let factor = (norm / current_norm).sqrt();

    psi.par_iter_mut().for_each(|psi_i| *psi_i *= factor);
}
