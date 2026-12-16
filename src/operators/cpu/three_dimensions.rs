use ndarray::parallel::prelude::*;
use ndarray::{Array3, Zip};
use ndrustfft::{ndfft_inplace_par, ndfft_par, ndifft_inplace_par};
use num_complex::Complex;

use crate::grid::Grid3D;
use crate::numerics::MIN_PAR_LEN;

pub(super) fn apply_kinetic_operator(
    psi: &Array3<Complex<f64>>,
    h_psi: &mut Array3<Complex<f64>>,
    grid: &Grid3D,
    mass_inv: f64,
) {
    ndfft_par(psi, h_psi, &grid.z.fft, 2);
    ndfft_inplace_par(h_psi, &grid.y.fft, 1);
    ndfft_inplace_par(h_psi, &grid.x.fft, 0);

    Zip::indexed(h_psi.view_mut())
        .into_par_iter()
        .with_min_len(MIN_PAR_LEN)
        .for_each(|((i, j, k), h_psi_ijk)| {
            let px = grid.x.mom[i];
            let py = grid.y.mom[j];
            let pz = grid.z.mom[k];
            *h_psi_ijk *= 0.5 * mass_inv * (px * px + py * py + pz * pz);
        });

    ndifft_inplace_par(h_psi, &grid.x.fft, 0);
    ndifft_inplace_par(h_psi, &grid.y.fft, 1);
    ndifft_inplace_par(h_psi, &grid.z.fft, 2);
}

pub(super) fn apply_rotating_operator(
    psi: &mut Array3<Complex<f64>>,
    h_psi: &mut Array3<Complex<f64>>,
    grid: &Grid3D,
    mass_inv: f64,
    (omega_x, omega_y, omega_z): (f64, f64, f64),
) {
    ndfft_par(&*psi, h_psi, &grid.x.fft, 0);
    Zip::indexed(h_psi.view_mut())
        .into_par_iter()
        .with_min_len(MIN_PAR_LEN)
        .for_each(|((i, j, k), h_psi_ijk)| {
            let rotation = omega_z * grid.y.pos[j] - omega_y * grid.z.pos[k];
            *h_psi_ijk *=
                (0.5 * mass_inv * grid.x.mom[i] + rotation) * grid.x.mom[i];
        });
    ndifft_inplace_par(h_psi, &grid.x.fft, 0);

    ndfft_inplace_par(h_psi, &grid.y.fft, 1);
    ndfft_inplace_par(&mut *psi, &grid.y.fft, 1);
    Zip::indexed(h_psi.view_mut())
        .and(&*psi)
        .into_par_iter()
        .with_min_len(MIN_PAR_LEN)
        .for_each(|((i, j, k), h_psi_ijk, &psi_ijk)| {
            let rotation = omega_x * grid.z.pos[k] - omega_z * grid.x.pos[i];
            *h_psi_ijk += (0.5 * mass_inv * grid.y.mom[j] + rotation)
                * grid.y.mom[j]
                * psi_ijk;
        });
    ndifft_inplace_par(h_psi, &grid.y.fft, 1);
    ndifft_inplace_par(&mut *psi, &grid.y.fft, 1);

    ndfft_inplace_par(h_psi, &grid.z.fft, 2);
    ndfft_inplace_par(&mut *psi, &grid.z.fft, 2);
    Zip::indexed(h_psi.view_mut())
        .and(&*psi)
        .into_par_iter()
        .with_min_len(MIN_PAR_LEN)
        .for_each(|((i, j, k), h_psi_ijk, &psi_ijk)| {
            let rotation = omega_y * grid.x.pos[i] - omega_x * grid.y.pos[j];
            *h_psi_ijk += (0.5 * mass_inv * grid.z.mom[k] + rotation)
                * grid.z.mom[k]
                * psi_ijk;
        });
    ndifft_inplace_par(h_psi, &grid.z.fft, 2);
    ndifft_inplace_par(&mut *psi, &grid.z.fft, 2);
}
