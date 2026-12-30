use ndarray::parallel::prelude::*;
use ndarray::{Array3, Zip};
use num_complex::Complex;

use crate::grid::Grid3D;
use crate::numerics::{
    MIN_PAR_LEN, fft_3d_into_cpu, fft_inplace_cpu, fft_into_cpu,
    ifft_3d_inplace_cpu, ifft_inplace_cpu,
};

pub(super) fn apply_kinetic_operator(
    psi: &Array3<Complex<f64>>,
    h_psi: &mut Array3<Complex<f64>>,
    grid: &Grid3D,
    mass_inv: f64,
) {
    fft_3d_into_cpu(psi, h_psi, grid);

    Zip::indexed(h_psi.view_mut())
        .into_par_iter()
        .with_min_len(MIN_PAR_LEN)
        .for_each(|((i, j, k), h_psi_ijk)| {
            let px = grid.x.mom[i];
            let py = grid.y.mom[j];
            let pz = grid.z.mom[k];
            *h_psi_ijk *= 0.5 * mass_inv * (px * px + py * py + pz * pz);
        });

    ifft_3d_inplace_cpu(h_psi, grid);
}

pub(super) fn apply_rotating_operator(
    psi: &mut Array3<Complex<f64>>,
    h_psi: &mut Array3<Complex<f64>>,
    grid: &Grid3D,
    mass_inv: f64,
    (omega_x, omega_y, omega_z): (f64, f64, f64),
) {
    fft_into_cpu(&*psi, h_psi, &grid.x);
    Zip::indexed(h_psi.view_mut())
        .into_par_iter()
        .with_min_len(MIN_PAR_LEN)
        .for_each(|((i, j, k), h_psi_ijk)| {
            let rotation = omega_z * grid.y.pos[j] - omega_y * grid.z.pos[k];
            *h_psi_ijk *=
                (0.5 * mass_inv * grid.x.mom[i] + rotation) * grid.x.mom[i];
        });
    ifft_inplace_cpu(h_psi, &grid.x);

    fft_inplace_cpu(h_psi, &grid.y);
    fft_inplace_cpu(&mut *psi, &grid.y);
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
    ifft_inplace_cpu(h_psi, &grid.y);
    ifft_inplace_cpu(&mut *psi, &grid.y);

    fft_inplace_cpu(h_psi, &grid.z);
    fft_inplace_cpu(&mut *psi, &grid.z);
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
    ifft_inplace_cpu(h_psi, &grid.z);
    ifft_inplace_cpu(&mut *psi, &grid.z);
}
