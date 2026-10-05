use ndarray::parallel::prelude::*;
use ndarray::{Array, Dimension};
use num_complex::Complex;

pub(crate) fn component_norm_sqr<D>(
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
    normalization: f64,
) where
    D: Dimension,
{
    let current_norm_sqr = component_norm_sqr(psi, measure);
    let factor = (normalization / current_norm_sqr).sqrt();

    psi.par_iter_mut().for_each(|psi_i| *psi_i *= factor);
}
