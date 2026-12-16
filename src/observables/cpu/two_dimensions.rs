use ndarray::parallel::prelude::*;
use ndarray::{Array2, Zip};
use ndrustfft::{ndfft_inplace_par, ndfft_par};
use num_complex::Complex;

use crate::grid::Grid2D;
use crate::numerics::{MIN_PAR_LEN, integrate_map};

pub(super) fn angular_momentum(
    psi: &Array2<Complex<f64>>,
    workspace: &mut Array2<Complex<f64>>,
    grid: &Grid2D,
    norm_sqr: f64,
) -> f64 {
    ndfft_par(psi, workspace, &grid.y.fft, 1);
    let xpy = integrate_map(
        workspace,
        grid.dxdy / grid.y.size as f64,
        |(i, j), psi_ij| grid.x.pos[i] * grid.y.mom[j] * psi_ij.norm_sqr(),
    );

    ndfft_par(psi, workspace, &grid.x.fft, 0);
    let ypx = integrate_map(
        workspace,
        grid.dxdy / grid.x.size as f64,
        |(i, j), psi_ij| grid.y.pos[j] * grid.x.mom[i] * psi_ij.norm_sqr(),
    );

    (xpy - ypx) / norm_sqr
}

#[derive(Debug, Default, Clone, Copy)]
pub(super) struct PositionMoments {
    pub(super) x: f64,
    pub(super) y: f64,
    pub(super) x_sqr: f64,
    pub(super) y_sqr: f64,
    pub(super) norm_sqr: f64,
}

impl PositionMoments {
    pub(super) fn add(&mut self, x: f64, y: f64, density: f64) {
        self.x += x * density;
        self.y += y * density;
        self.x_sqr += x * x * density;
        self.y_sqr += y * y * density;
        self.norm_sqr += density;
    }

    pub(super) fn merge(&mut self, other: Self) {
        self.x += other.x;
        self.y += other.y;
        self.x_sqr += other.x_sqr;
        self.y_sqr += other.y_sqr;
        self.norm_sqr += other.norm_sqr;
    }

    pub(super) fn scale(&mut self, weight: f64) {
        self.x *= weight;
        self.y *= weight;
        self.x_sqr *= weight;
        self.y_sqr *= weight;
        self.norm_sqr *= weight;
    }
}

pub(super) fn position_moments(
    psi: &Array2<Complex<f64>>,
    grid: &Grid2D,
) -> PositionMoments {
    let mut moments = Zip::indexed(psi)
        .into_par_iter()
        .with_min_len(MIN_PAR_LEN)
        .fold(PositionMoments::default, |mut moments, ((i, j), psi_ij)| {
            moments.add(grid.x.pos[i], grid.y.pos[j], psi_ij.norm_sqr());
            moments
        })
        .reduce(PositionMoments::default, |mut left, right| {
            left.merge(right);
            left
        });
    moments.scale(grid.dxdy);

    moments
}

#[derive(Debug, Default, Clone, Copy)]
pub(super) struct MomentumQuantities {
    pub(super) px: f64,
    pub(super) py: f64,
    pub(super) px_sqr: f64,
    pub(super) py_sqr: f64,
    pub(super) norm_sqr: f64,
}

pub(super) fn momentum_quantities(
    psi: &Array2<Complex<f64>>,
    workspace: &mut Array2<Complex<f64>>,
    grid: &Grid2D,
) -> MomentumQuantities {
    ndfft_par(psi, workspace, &grid.y.fft, 1);
    ndfft_inplace_par(workspace, &grid.x.fft, 0);

    let mut quantities = Zip::indexed(&*workspace)
        .into_par_iter()
        .with_min_len(MIN_PAR_LEN)
        .fold(
            MomentumQuantities::default,
            |mut quantities, ((i, j), psi_p_ij)| {
                let px = grid.x.mom[i];
                let py = grid.y.mom[j];
                let density = psi_p_ij.norm_sqr();
                quantities.px += px * density;
                quantities.py += py * density;
                quantities.px_sqr += px * px * density;
                quantities.py_sqr += py * py * density;
                quantities.norm_sqr += density;

                quantities
            },
        )
        .reduce(MomentumQuantities::default, |mut left, right| {
            left.px += right.px;
            left.py += right.py;
            left.px_sqr += right.px_sqr;
            left.py_sqr += right.py_sqr;
            left.norm_sqr += right.norm_sqr;

            left
        });

    let weight = grid.dxdy / (grid.x.size * grid.y.size) as f64;
    quantities.px *= weight;
    quantities.py *= weight;
    quantities.px_sqr *= weight;
    quantities.py_sqr *= weight;
    quantities.norm_sqr *= weight;

    quantities
}
