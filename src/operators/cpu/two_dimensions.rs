use ndarray::parallel::prelude::*;
use ndarray::{Array2, Zip};
use num_complex::Complex;

use crate::grid::Grid2D;
use crate::numerics::{
    MIN_PAR_LEN, fft_2d_into_cpu, fft_inplace_cpu, fft_into_cpu,
    ifft_2d_inplace_cpu, ifft_inplace_cpu,
};

pub(super) fn apply_kinetic_operator(
    psi: &Array2<Complex<f64>>,
    h_psi: &mut Array2<Complex<f64>>,
    grid: &Grid2D,
    mass_inv: f64,
) {
    fft_2d_into_cpu(psi, h_psi, grid);

    Zip::indexed(h_psi.view_mut())
        .into_par_iter()
        .with_min_len(MIN_PAR_LEN)
        .for_each(|((i, j), h_psi_ij)| {
            let px = grid.x.mom[i];
            let py = grid.y.mom[j];
            *h_psi_ij *= 0.5 * mass_inv * (px * px + py * py);
        });

    ifft_2d_inplace_cpu(h_psi, grid);
}

pub(super) fn apply_rotating_operator(
    psi: &mut Array2<Complex<f64>>,
    h_psi: &mut Array2<Complex<f64>>,
    grid: &Grid2D,
    mass_inv: f64,
    omega: f64,
) {
    fft_into_cpu(&*psi, h_psi, &grid.x);
    Zip::indexed(h_psi.view_mut())
        .into_par_iter()
        .with_min_len(MIN_PAR_LEN)
        .for_each(|((i, j), h_psi_ij)| {
            *h_psi_ij *= 0.5 * mass_inv * grid.x.mom[i] * grid.x.mom[i]
                + omega * grid.y.pos[j] * grid.x.mom[i];
        });
    ifft_inplace_cpu(h_psi, &grid.x);

    fft_inplace_cpu(h_psi, &grid.y);
    fft_inplace_cpu(&mut *psi, &grid.y);
    Zip::indexed(h_psi.view_mut())
        .and(&*psi)
        .into_par_iter()
        .with_min_len(MIN_PAR_LEN)
        .for_each(|((i, j), h_psi_ij, &psi_ij)| {
            *h_psi_ij += (0.5 * mass_inv * grid.y.mom[j] * grid.y.mom[j]
                - omega * grid.x.pos[i] * grid.y.mom[j])
                * psi_ij;
        });
    ifft_inplace_cpu(h_psi, &grid.y);
    ifft_inplace_cpu(&mut *psi, &grid.y);
}
