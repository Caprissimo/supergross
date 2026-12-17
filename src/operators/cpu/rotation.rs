use ndarray::parallel::prelude::*;
use ndarray::{Array2, Zip};
use ndrustfft::{ndfft_inplace_par, ndifft_inplace_par};
use num_complex::Complex;

use crate::grid::Grid2D;
use crate::numerics::MIN_PAR_LEN;

pub(super) fn build_rotating_operator_2d(
    grid: &Grid2D,
    op: (&mut Array2<f64>, &mut Array2<f64>),
    step: f64,
    mass_inv: f64,
    omega: f64,
) {
    build_factors_2d(grid, op, step, mass_inv, omega, f64::exp);
}

pub(super) fn build_rotating_operator_complex_2d(
    grid: &Grid2D,
    op: (&mut Array2<Complex<f64>>, &mut Array2<Complex<f64>>),
    step: f64,
    mass_inv: f64,
    omega: f64,
) {
    build_factors_2d(grid, op, step, mass_inv, omega, |phase| {
        Complex::from_polar(1.0, phase)
    });
}

fn build_factors_2d<T: Send>(
    grid: &Grid2D,
    op: (&mut Array2<T>, &mut Array2<T>),
    step: f64,
    mass_inv: f64,
    omega: f64,
    factor: impl Fn(f64) -> T + Sync,
) {
    Zip::indexed(op.0.view_mut())
        .and(op.1)
        .into_par_iter()
        .with_min_len(MIN_PAR_LEN)
        .for_each(|((i, j), op_x, op_y)| {
            let px = grid.x.mom[i];
            let py = grid.y.mom[j];
            let a = 0.5 * mass_inv * px * px + omega * grid.y.pos[j] * px;
            let b = 0.5 * mass_inv * py * py - omega * grid.x.pos[i] * py;
            *op_x = factor(-step * a);
            *op_y = factor(-step * b);
        });
}

pub(crate) fn apply_rotating_step_2d<T: Copy + Sync>(
    psi: &mut Array2<Complex<f64>>,
    grid: &Grid2D,
    op_x: &Array2<T>,
    op_y: &Array2<T>,
    reverse: bool,
) where
    Complex<f64>: std::ops::MulAssign<T>,
{
    let mut axes = [(0, &grid.x.fft, op_x), (1, &grid.y.fft, op_y)];
    if reverse {
        axes.reverse();
    }

    for (axis, fft, op) in axes {
        ndfft_inplace_par(psi, fft, axis);
        Zip::from(psi.view_mut())
            .and(op)
            .into_par_iter()
            .with_min_len(MIN_PAR_LEN)
            .for_each(|(value, &factor)| *value *= factor);
        ndifft_inplace_par(psi, fft, axis);
    }
}
