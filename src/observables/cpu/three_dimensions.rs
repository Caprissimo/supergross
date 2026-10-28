use ndarray::{Array3, Zip};
use ndrustfft::{ndfft_inplace_par, ndfft_par};
use num_complex::Complex;

use crate::grid::Grid3D;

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
    let mut moments = Zip::indexed(psi).par_fold(
        PositionMoments::default,
        |mut moments, (i, j, k), psi_ijk| {
            moments.add(
                grid.x.pos[i],
                grid.y.pos[j],
                grid.z.pos[k],
                psi_ijk.norm_sqr(),
            );
            moments
        },
        |mut left, right| {
            left.merge(right);
            left
        },
    );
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

    let mut quantities = Zip::indexed(&*workspace).par_fold(
        MomentumQuantities::default,
        |mut quantities, (i, j, k), psi_p_ijk| {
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
        |mut left, right| {
            left.px += right.px;
            left.py += right.py;
            left.pz += right.pz;
            left.px_sqr += right.px_sqr;
            left.py_sqr += right.py_sqr;
            left.pz_sqr += right.pz_sqr;
            left.norm_sqr += right.norm_sqr;

            left
        },
    );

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
