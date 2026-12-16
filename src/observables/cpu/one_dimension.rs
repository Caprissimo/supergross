use ndarray::parallel::prelude::*;
use ndarray::{Array1, Zip};
use ndrustfft::ndfft_par;
use num_complex::Complex;

use crate::grid::Grid1D;
use crate::numerics::MIN_PAR_LEN;

#[derive(Debug, Default, Clone, Copy)]
pub(super) struct PositionMoments {
    pub(super) x: f64,
    pub(super) x_sqr: f64,
    pub(super) norm_sqr: f64,
}

impl PositionMoments {
    pub(super) fn add(&mut self, x: f64, density: f64) {
        self.x += x * density;
        self.x_sqr += x * x * density;
        self.norm_sqr += density;
    }

    pub(super) fn merge(&mut self, other: Self) {
        self.x += other.x;
        self.x_sqr += other.x_sqr;
        self.norm_sqr += other.norm_sqr;
    }

    pub(super) fn scale(&mut self, weight: f64) {
        self.x *= weight;
        self.x_sqr *= weight;
        self.norm_sqr *= weight;
    }
}

pub(super) fn position_moments(
    psi: &Array1<Complex<f64>>,
    grid: &Grid1D,
) -> PositionMoments {
    let mut moments = Zip::from(psi)
        .and(&grid.x.pos)
        .into_par_iter()
        .with_min_len(MIN_PAR_LEN)
        .fold(PositionMoments::default, |mut moments, (psi_i, &x)| {
            moments.add(x, psi_i.norm_sqr());
            moments
        })
        .reduce(PositionMoments::default, |mut left, right| {
            left.merge(right);
            left
        });
    moments.scale(grid.x.spacing);

    moments
}

#[derive(Debug, Default, Clone, Copy)]
pub(super) struct MomentumQuantities {
    pub(super) momentum_integral: f64,
    pub(super) momentum_sqr_integral: f64,
    pub(super) norm_sqr: f64,
}

pub(super) fn momentum_quantities(
    psi: &Array1<Complex<f64>>,
    workspace: &mut Array1<Complex<f64>>,
    grid: &Grid1D,
) -> MomentumQuantities {
    ndfft_par(psi, workspace, &grid.x.fft, 0);

    let mut quantities = Zip::from(&*workspace)
        .and(&grid.x.mom)
        .into_par_iter()
        .with_min_len(MIN_PAR_LEN)
        .fold(
            MomentumQuantities::default,
            |mut quantities, (psi_p_i, &p)| {
                let density = psi_p_i.norm_sqr();

                quantities.momentum_integral += p * density;
                quantities.momentum_sqr_integral += p * p * density;
                quantities.norm_sqr += density;

                quantities
            },
        )
        .reduce(MomentumQuantities::default, |mut left, right| {
            left.momentum_integral += right.momentum_integral;
            left.momentum_sqr_integral += right.momentum_sqr_integral;
            left.norm_sqr += right.norm_sqr;

            left
        });

    let weight = grid.x.spacing / grid.x.size as f64;
    quantities.norm_sqr *= weight;
    quantities.momentum_integral *= weight;
    quantities.momentum_sqr_integral *= weight;

    quantities
}
