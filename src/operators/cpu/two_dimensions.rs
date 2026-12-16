use ndarray::parallel::prelude::*;
use ndarray::{Array2, Zip};
use ndrustfft::{ndfft_inplace_par, ndfft_par, ndifft_inplace_par};
use num_complex::Complex;

use crate::grid::Grid2D;
use crate::numerics::MIN_PAR_LEN;

pub(super) fn apply_kinetic_operator(
    psi: &Array2<Complex<f64>>,
    h_psi: &mut Array2<Complex<f64>>,
    grid: &Grid2D,
    mass_inv: f64,
) {
    ndfft_par(psi, h_psi, &grid.y.fft, 1);
    ndfft_inplace_par(h_psi, &grid.x.fft, 0);

    Zip::indexed(h_psi.view_mut())
        .into_par_iter()
        .with_min_len(MIN_PAR_LEN)
        .for_each(|((i, j), h_psi_ij)| {
            let px = grid.x.mom[i];
            let py = grid.y.mom[j];
            *h_psi_ij *= 0.5 * mass_inv * (px * px + py * py);
        });

    ndifft_inplace_par(h_psi, &grid.x.fft, 0);
    ndifft_inplace_par(h_psi, &grid.y.fft, 1);
}

pub(super) fn apply_rotating_operator(
    psi: &mut Array2<Complex<f64>>,
    h_psi: &mut Array2<Complex<f64>>,
    grid: &Grid2D,
    mass_inv: f64,
    omega: f64,
) {
    ndfft_par(&*psi, h_psi, &grid.x.fft, 0);
    Zip::indexed(h_psi.view_mut())
        .into_par_iter()
        .with_min_len(MIN_PAR_LEN)
        .for_each(|((i, j), h_psi_ij)| {
            *h_psi_ij *= 0.5 * mass_inv * grid.x.mom[i] * grid.x.mom[i]
                + omega * grid.y.pos[j] * grid.x.mom[i];
        });
    ndifft_inplace_par(h_psi, &grid.x.fft, 0);

    ndfft_inplace_par(h_psi, &grid.y.fft, 1);
    ndfft_inplace_par(&mut *psi, &grid.y.fft, 1);
    Zip::indexed(h_psi.view_mut())
        .and(&*psi)
        .into_par_iter()
        .with_min_len(MIN_PAR_LEN)
        .for_each(|((i, j), h_psi_ij, &psi_ij)| {
            *h_psi_ij += (0.5 * mass_inv * grid.y.mom[j] * grid.y.mom[j]
                - omega * grid.x.pos[i] * grid.y.mom[j])
                * psi_ij;
        });
    ndifft_inplace_par(h_psi, &grid.y.fft, 1);
    ndifft_inplace_par(&mut *psi, &grid.y.fft, 1);
}
