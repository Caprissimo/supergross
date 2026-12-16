use ndarray::parallel::prelude::*;
use ndarray::{Array1, Zip};
use num_complex::Complex;

use crate::numerics::MIN_PAR_LEN;

pub(crate) fn build_kinetic_operator_1d(
    p: &Array1<f64>,
    op: &mut Array1<f64>,
    step: f64,
    mass_inv: f64,
    velocity: f64,
) {
    Zip::from(op)
        .and(p)
        .into_par_iter()
        .with_min_len(MIN_PAR_LEN)
        .for_each(|(op, &p)| {
            *op = (-0.5 * step * mass_inv * p * p + velocity * step * p).exp();
        });
}

pub(crate) fn build_kinetic_operator_2d(
    p: (&Array1<f64>, &Array1<f64>),
    op: (&mut Array1<f64>, &mut Array1<f64>),
    step: f64,
    mass_inv: f64,
) {
    build_kinetic_operator_1d(p.0, op.0, step, mass_inv, 0.0);
    build_kinetic_operator_1d(p.1, op.1, step, mass_inv, 0.0);
}

pub(crate) fn build_kinetic_operator_3d(
    p: (&Array1<f64>, &Array1<f64>, &Array1<f64>),
    op: (&mut Array1<f64>, &mut Array1<f64>, &mut Array1<f64>),
    step: f64,
    mass_inv: f64,
) {
    build_kinetic_operator_1d(p.0, op.0, step, mass_inv, 0.0);
    build_kinetic_operator_1d(p.1, op.1, step, mass_inv, 0.0);
    build_kinetic_operator_1d(p.2, op.2, step, mass_inv, 0.0);
}

pub(crate) fn build_kinetic_operator_complex_1d(
    p: &Array1<f64>,
    op: &mut Array1<Complex<f64>>,
    step: f64,
    mass_inv: f64,
    velocity: f64,
) {
    Zip::from(op)
        .and(p)
        .into_par_iter()
        .with_min_len(MIN_PAR_LEN)
        .for_each(|(op, &p)| {
            *op = Complex::from_polar(
                1.0,
                -0.5 * step * mass_inv * p * p + velocity * step * p,
            );
        });
}

pub(crate) fn build_kinetic_operator_complex_2d(
    p: (&Array1<f64>, &Array1<f64>),
    op: (&mut Array1<Complex<f64>>, &mut Array1<Complex<f64>>),
    step: f64,
    mass_inv: f64,
) {
    build_kinetic_operator_complex_1d(p.0, op.0, step, mass_inv, 0.0);
    build_kinetic_operator_complex_1d(p.1, op.1, step, mass_inv, 0.0);
}

pub(crate) fn build_kinetic_operator_complex_3d(
    p: (&Array1<f64>, &Array1<f64>, &Array1<f64>),
    op: (
        &mut Array1<Complex<f64>>,
        &mut Array1<Complex<f64>>,
        &mut Array1<Complex<f64>>,
    ),
    step: f64,
    mass_inv: f64,
) {
    build_kinetic_operator_complex_1d(p.0, op.0, step, mass_inv, 0.0);
    build_kinetic_operator_complex_1d(p.1, op.1, step, mass_inv, 0.0);
    build_kinetic_operator_complex_1d(p.2, op.2, step, mass_inv, 0.0);
}
