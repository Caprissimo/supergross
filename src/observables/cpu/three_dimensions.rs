use ndarray::parallel::prelude::*;
use ndarray::{Array3, Zip};
use ndrustfft::{ndfft_inplace_par, ndfft_par};
use num_complex::Complex;

use crate::grid::Grid3D;
use crate::numerics::MIN_PAR_LEN;

pub(super) fn angular_momentum_axes(
    psi: &Array3<Complex<f64>>,
    workspace: &mut Array3<Complex<f64>>,
    grid: &Grid3D,
    norm_sqr: f64,
) -> (f64, f64, f64) {
    ndfft_par(psi, workspace, &grid.x.fft, 0);
    let (zpx, ypx) = angular_momentum_terms(workspace, |(i, j, k)| {
        (grid.x.mom[i], grid.z.pos[k], grid.y.pos[j])
    });

    ndfft_par(psi, workspace, &grid.y.fft, 1);
    let (xpy, zpy) = angular_momentum_terms(workspace, |(i, j, k)| {
        (grid.y.mom[j], grid.x.pos[i], grid.z.pos[k])
    });

    ndfft_par(psi, workspace, &grid.z.fft, 2);
    let (ypz, xpz) = angular_momentum_terms(workspace, |(i, j, k)| {
        (grid.z.mom[k], grid.y.pos[j], grid.x.pos[i])
    });

    let weight = grid.dxdydz / norm_sqr;
    let nx = grid.x.size as f64;
    let ny = grid.y.size as f64;
    let nz = grid.z.size as f64;

    (
        weight * (ypz / nz - zpy / ny),
        weight * (zpx / nx - xpz / nz),
        weight * (xpy / ny - ypx / nx),
    )
}

fn angular_momentum_terms(
    workspace: &Array3<Complex<f64>>,
    coordinates: impl Fn((usize, usize, usize)) -> (f64, f64, f64) + Sync,
) -> (f64, f64) {
    Zip::indexed(workspace)
        .into_par_iter()
        .with_min_len(MIN_PAR_LEN)
        .fold(
            || (0.0, 0.0),
            |(sum1, sum2), (index, psi)| {
                let (momentum, position1, position2) = coordinates(index);
                let weight = momentum * psi.norm_sqr();
                (sum1 + position1 * weight, sum2 + position2 * weight)
            },
        )
        .reduce(
            || (0.0, 0.0),
            |(left1, left2), (right1, right2)| (left1 + right1, left2 + right2),
        )
}

#[derive(Debug, Default, Clone, Copy)]
pub(super) struct PositionMoments {
    pub(super) x: f64,
    pub(super) y: f64,
    pub(super) z: f64,
    pub(super) x_sqr: f64,
    pub(super) y_sqr: f64,
    pub(super) z_sqr: f64,
    pub(super) norm_sqr: f64,
}

impl PositionMoments {
    pub(super) fn add(&mut self, x: f64, y: f64, z: f64, density: f64) {
        self.x += x * density;
        self.y += y * density;
        self.z += z * density;
        self.x_sqr += x * x * density;
        self.y_sqr += y * y * density;
        self.z_sqr += z * z * density;
        self.norm_sqr += density;
    }

    pub(super) fn merge(&mut self, other: Self) {
        self.x += other.x;
        self.y += other.y;
        self.z += other.z;
        self.x_sqr += other.x_sqr;
        self.y_sqr += other.y_sqr;
        self.z_sqr += other.z_sqr;
        self.norm_sqr += other.norm_sqr;
    }

    pub(super) fn scale(&mut self, weight: f64) {
        self.x *= weight;
        self.y *= weight;
        self.z *= weight;
        self.x_sqr *= weight;
        self.y_sqr *= weight;
        self.z_sqr *= weight;
        self.norm_sqr *= weight;
    }
}

pub(super) fn position_moments(
    psi: &Array3<Complex<f64>>,
    grid: &Grid3D,
) -> PositionMoments {
    let mut moments = Zip::indexed(psi)
        .into_par_iter()
        .with_min_len(MIN_PAR_LEN)
        .fold(
            PositionMoments::default,
            |mut moments, ((i, j, k), psi_ijk)| {
                moments.add(
                    grid.x.pos[i],
                    grid.y.pos[j],
                    grid.z.pos[k],
                    psi_ijk.norm_sqr(),
                );
                moments
            },
        )
        .reduce(PositionMoments::default, |mut left, right| {
            left.merge(right);
            left
        });
    moments.scale(grid.dxdydz);

    moments
}

#[derive(Debug, Default, Clone, Copy)]
pub(super) struct MomentumQuantities {
    pub(super) px: f64,
    pub(super) py: f64,
    pub(super) pz: f64,
    pub(super) px_sqr: f64,
    pub(super) py_sqr: f64,
    pub(super) pz_sqr: f64,
    pub(super) norm_sqr: f64,
}

pub(super) fn momentum_quantities(
    psi: &Array3<Complex<f64>>,
    workspace: &mut Array3<Complex<f64>>,
    grid: &Grid3D,
) -> MomentumQuantities {
    ndfft_par(psi, workspace, &grid.z.fft, 2);
    ndfft_inplace_par(workspace, &grid.y.fft, 1);
    ndfft_inplace_par(workspace, &grid.x.fft, 0);

    let mut quantities = Zip::indexed(&*workspace)
        .into_par_iter()
        .with_min_len(MIN_PAR_LEN)
        .fold(
            MomentumQuantities::default,
            |mut quantities, ((i, j, k), psi_p_ijk)| {
                let px = grid.x.mom[i];
                let py = grid.y.mom[j];
                let pz = grid.z.mom[k];
                let density = psi_p_ijk.norm_sqr();
                quantities.px += px * density;
                quantities.py += py * density;
                quantities.pz += pz * density;
                quantities.px_sqr += px * px * density;
                quantities.py_sqr += py * py * density;
                quantities.pz_sqr += pz * pz * density;
                quantities.norm_sqr += density;

                quantities
            },
        )
        .reduce(MomentumQuantities::default, |mut left, right| {
            left.px += right.px;
            left.py += right.py;
            left.pz += right.pz;
            left.px_sqr += right.px_sqr;
            left.py_sqr += right.py_sqr;
            left.pz_sqr += right.pz_sqr;
            left.norm_sqr += right.norm_sqr;

            left
        });

    let weight = grid.dxdydz / (grid.x.size * grid.y.size * grid.z.size) as f64;
    quantities.px *= weight;
    quantities.py *= weight;
    quantities.pz *= weight;
    quantities.px_sqr *= weight;
    quantities.py_sqr *= weight;
    quantities.pz_sqr *= weight;
    quantities.norm_sqr *= weight;

    quantities
}
