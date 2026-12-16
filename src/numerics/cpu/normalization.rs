use ndarray::parallel::prelude::*;
use ndarray::{Array, Dimension};
use num_complex::Complex;

use super::MIN_PAR_LEN;

use crate::error::{Result, SuperGrossError};

pub(crate) fn component_norm_sqr_cpu<D>(
    psi: &Array<Complex<f64>, D>,
    measure: f64,
) -> f64
where
    D: Dimension,
{
    measure
        * psi
            .par_iter()
            .with_min_len(MIN_PAR_LEN)
            .map(|psi_i| psi_i.norm_sqr())
            .sum::<f64>()
}

pub(crate) fn normalize_component_cpu<D>(
    psi: &mut Array<Complex<f64>, D>,
    measure: f64,
    target_norm_sqr: f64,
) -> Result<()>
where
    D: Dimension,
{
    let current_norm_sqr = component_norm_sqr_cpu(psi, measure);
    if !current_norm_sqr.is_finite() || current_norm_sqr <= 0.0 {
        return Err(SuperGrossError::NormalizationFailed {
            reason: "order parameter norm squared must be finite and positive",
        });
    }
    let factor = (target_norm_sqr / current_norm_sqr).sqrt();
    if !factor.is_finite() || factor <= 0.0 {
        return Err(SuperGrossError::NormalizationFailed {
            reason: "normalization factor must be finite and positive",
        });
    }

    psi.par_iter_mut()
        .with_min_len(MIN_PAR_LEN)
        .for_each(|psi_i| *psi_i *= factor);

    Ok(())
}
