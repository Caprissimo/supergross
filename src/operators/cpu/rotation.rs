use ndarray::parallel::prelude::*;
use ndarray::{Array2, Array3, Zip};
use ndrustfft::{ndfft_inplace_par, ndifft_inplace_par};
use num_complex::Complex;

use crate::grid::{Axis, Grid2D, Grid3D};
use crate::numerics::MIN_PAR_LEN;

pub(crate) struct RotatingOperator3D<T> {
    pub(crate) xy: (Array2<T>, Array2<T>),
    pub(crate) xz: (Array2<T>, Array2<T>),
    pub(crate) yz: (Array2<T>, Array2<T>),
}

impl<T: Default> RotatingOperator3D<T> {
    pub(crate) fn new(grid: &Grid3D) -> Self {
        let plane = |shape| (Array2::default(shape), Array2::default(shape));

        Self {
            xy: plane((grid.x.size, grid.y.size)),
            xz: plane((grid.x.size, grid.z.size)),
            yz: plane((grid.y.size, grid.z.size)),
        }
    }
}

pub(super) fn build_rotating_operator_2d(
    axes: (&Axis, &Axis),
    op: (&mut Array2<f64>, &mut Array2<f64>),
    step: f64,
    mass_inv: f64,
    omega: f64,
) {
    build_factors_2d(axes, op, step, mass_inv, omega, f64::exp);
}

pub(super) fn build_rotating_operator_complex_2d(
    axes: (&Axis, &Axis),
    op: (&mut Array2<Complex<f64>>, &mut Array2<Complex<f64>>),
    step: f64,
    mass_inv: f64,
    omega: f64,
) {
    build_factors_2d(axes, op, step, mass_inv, omega, |phase| {
        Complex::from_polar(1.0, phase)
    });
}

pub(super) fn build_rotating_operator_3d<T>(
    grid: &Grid3D,
    op: &mut RotatingOperator3D<T>,
    step: f64,
    mass_inv: f64,
    (wx, wy, wz): (f64, f64, f64),
    op_omega: Option<(f64, f64, f64)>,
    build_plane: impl Fn(
        (&Axis, &Axis),
        (&mut Array2<T>, &mut Array2<T>),
        f64,
        f64,
        f64,
    ),
) {
    let half_mass_inv = 0.5 * mass_inv;
    if op_omega.is_none_or(|w| w.2 != wz) {
        build_plane(
            (&grid.x, &grid.y),
            (&mut op.xy.0, &mut op.xy.1),
            step,
            half_mass_inv,
            wz,
        );
    }
    if op_omega.is_none_or(|w| w.1 != wy) {
        build_plane(
            (&grid.x, &grid.z),
            (&mut op.xz.0, &mut op.xz.1),
            step,
            half_mass_inv,
            -wy,
        );
    }
    if op_omega.is_none_or(|w| w.0 != wx) {
        build_plane(
            (&grid.y, &grid.z),
            (&mut op.yz.0, &mut op.yz.1),
            step,
            half_mass_inv,
            wx,
        );
    }
}

fn build_factors_2d<T: Send>(
    (a, b): (&Axis, &Axis),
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
        .for_each(|((i, j), op_a, op_b)| {
            let pa = a.mom[i];
            let pb = b.mom[j];
            let energy_a = 0.5 * mass_inv * pa * pa + omega * b.pos[j] * pa;
            let energy_b = 0.5 * mass_inv * pb * pb - omega * a.pos[i] * pb;
            *op_a = factor(-step * energy_a);
            *op_b = factor(-step * energy_b);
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

pub(crate) fn apply_rotating_step_3d<T: Copy + Sync>(
    psi: &mut Array3<Complex<f64>>,
    grid: &Grid3D,
    op: &RotatingOperator3D<T>,
    reverse: bool,
) where
    T: std::ops::Mul<Output = T>,
    Complex<f64>: std::ops::MulAssign<T>,
{
    fn plane<T>(op: &Array2<T>, axis: usize) -> ndarray::ArrayView3<'_, T> {
        op.view().insert_axis(ndarray::Axis(axis))
    }

    let mut axes = [
        (0, &grid.x.fft, plane(&op.xy.0, 2), plane(&op.xz.0, 1)),
        (1, &grid.y.fft, plane(&op.xy.1, 2), plane(&op.yz.0, 0)),
        (2, &grid.z.fft, plane(&op.xz.1, 1), plane(&op.yz.1, 0)),
    ];
    if reverse {
        axes.reverse();
    }

    for (axis, fft, a, b) in axes {
        ndfft_inplace_par(psi, fft, axis);
        Zip::from(psi.view_mut())
            .and_broadcast(a)
            .and_broadcast(b)
            .into_par_iter()
            .with_min_len(MIN_PAR_LEN)
            .for_each(|(value, &a, &b)| *value *= a * b);
        ndifft_inplace_par(psi, fft, axis);
    }
}
