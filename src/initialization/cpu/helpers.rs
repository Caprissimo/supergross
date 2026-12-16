use ndarray::parallel::prelude::*;
use std::f64::consts::TAU;

use ndarray::{Array1, Array2, Array3, Zip};
use num_complex::Complex;

use crate::error::Result;
use crate::initialization::azimuthal_mode_weight_ratios;
use crate::numerics::{MIN_PAR_LEN, normalize_component_cpu};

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
        .into_par_iter()
        .with_min_len(MIN_PAR_LEN)
        .for_each(|(psi_i, &x)| *psi_i = init(x).into());

    normalize_component_cpu(psi, spacing, normalization)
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
    Zip::indexed(&mut *psi)
        .into_par_iter()
        .with_min_len(MIN_PAR_LEN)
        .for_each(|((i, j), psi_ij)| {
            *psi_ij = init((x_positions[i], y_positions[j])).into()
        });

    normalize_component_cpu(psi, dxdy, normalization)
}

pub(super) fn initialize_psi_3d<F, R>(
    psi: &mut Array3<Complex<f64>>,
    x_positions: &Array1<f64>,
    y_positions: &Array1<f64>,
    z_positions: &Array1<f64>,
    dxdydz: f64,
    normalization: f64,
    init: F,
) -> Result<()>
where
    F: Fn((f64, f64, f64)) -> R + Sync,
    R: Into<Complex<f64>>,
{
    Zip::indexed(&mut *psi)
        .into_par_iter()
        .with_min_len(MIN_PAR_LEN)
        .for_each(|((i, j, k), psi_ijk)| {
            *psi_ijk =
                init((x_positions[i], y_positions[j], z_positions[k])).into()
        });

    normalize_component_cpu(psi, dxdydz, normalization)
}

pub(super) fn gaussian_modes_1d(
    length: f64,
    omega: f64,
    coefficients: &[f64],
) -> impl Fn(f64) -> Complex<f64> + Sync {
    move |x| {
        let phase = TAU * (x / length);
        let modes: Complex<f64> = coefficients
            .iter()
            .enumerate()
            .map(|(n, &c)| Complex::from_polar(c, n as f64 * phase))
            .sum();

        modes * (-0.5 * omega * x * x).exp()
    }
}

pub(super) fn gaussian_modes_2d(
    omega: (f64, f64),
    coefficients: &[f64],
) -> impl Fn((f64, f64)) -> Complex<f64> + Sync {
    let (&constant, higher_modes) = coefficients.split_first().unwrap();
    let weight_ratios = azimuthal_mode_weight_ratios(omega, coefficients.len());
    let (omega_x, omega_y) = omega;

    move |(x, y)| {
        let position = Complex::new(x, y);
        let mut term = Complex::new(1.0, 0.0);
        let mut modes = Complex::new(constant, 0.0);
        for (&coefficient, &ratio) in
            higher_modes.iter().zip(&weight_ratios[1..])
        {
            term *= position * ratio;
            modes += term * coefficient;
        }

        modes * (-0.5 * (omega_x * x * x + omega_y * y * y)).exp()
    }
}

pub(super) fn gaussian_modes_3d(
    (omega_x, omega_y, omega_z): (f64, f64, f64),
    coefficients: &[f64],
) -> impl Fn((f64, f64, f64)) -> Complex<f64> + Sync {
    let transverse = gaussian_modes_2d((omega_x, omega_y), coefficients);

    move |(x, y, z)| transverse((x, y)) * (-0.5 * omega_z * z * z).exp()
}
