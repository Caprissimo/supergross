use ndarray::{Array1, Array2, Zip};
use num_complex::Complex;

use crate::error::Result;
use crate::numerics::normalize_component;

pub(super) fn initialize_psi_1d<F, R>(
    psi: &mut Array1<Complex<f64>>,
    positions: &Array1<f64>,
    spacing: f64,
    normalization: f64,
    init: F,
) -> Result<()>
where
    F: Fn(f64) -> R + Sync,
    R: Into<Complex<f64>>,
{
    Zip::from(&mut *psi)
        .and(positions)
        .par_for_each(|psi_i, &x| *psi_i = init(x).into());

    normalize_component(psi, spacing, normalization)
}

pub(super) fn initialize_psi_2d<F, R>(
    psi: &mut Array2<Complex<f64>>,
    x_positions: &Array1<f64>,
    y_positions: &Array1<f64>,
    dxdy: f64,
    normalization: f64,
    init: F,
) -> Result<()>
where
    F: Fn((f64, f64)) -> R + Sync,
    R: Into<Complex<f64>>,
{
    Zip::indexed(&mut *psi).par_for_each(|(i, j), psi_ij| {
        *psi_ij = init((x_positions[i], y_positions[j])).into()
    });

    normalize_component(psi, dxdy, normalization)
}
