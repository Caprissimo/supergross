use ndarray::{Array3, Zip};
use ndrustfft::{ndfft_inplace_par, ndifft_inplace_par};
use num_complex::Complex;

use crate::dipolar::DipolarInteraction3D1C;
use crate::dipolar::sys_3d1c::CUTOFF_EXPANSION_THRESHOLD;
use crate::error::Result;
use crate::grid::Grid3D;
use crate::numerics::normalize_vector3;

impl DipolarInteraction3D1C {
    pub(crate) fn update_potential_cpu(
        &mut self,
        psi: &Array3<Complex<f64>>,
        grid: &Grid3D,
        time: f64,
    ) -> Result<()> {
        let strength = (self.strength)(time);
        let (ex, ey, ez) =
            normalize_vector3("direction", (self.direction)(time))?;
        let radius = self.cutoff_radius;
        let phi = &mut self.workspace;
        Zip::from(phi.view_mut())
            .and(psi)
            .par_for_each(|phi_ijk, psi_ijk| {
                *phi_ijk = Complex::new(psi_ijk.norm_sqr(), 0.0);
            });

        ndfft_inplace_par(phi, &grid.z.fft, 2);
        ndfft_inplace_par(phi, &grid.y.fft, 1);
        ndfft_inplace_par(phi, &grid.x.fft, 0);

        Zip::indexed(phi.view_mut()).par_for_each(|(i, j, k), phi_ijk| {
            let kx = grid.x.mom[i];
            let ky = grid.y.mom[j];
            let kz = grid.z.mom[k];
            let k_sqr = kx * kx + ky * ky + kz * kz;
            if k_sqr == 0.0 {
                *phi_ijk = Complex::new(0.0, 0.0);
                return;
            }

            let xi = radius * k_sqr.sqrt();
            let xi_sqr = xi * xi;
            let cutoff = if xi < CUTOFF_EXPANSION_THRESHOLD {
                xi_sqr * (0.1 + xi_sqr * (-1.0 / 280.0 + xi_sqr / 15120.0))
            } else {
                let (sin, cos) = xi.sin_cos();
                1.0 + 3.0 * (cos - sin / xi) / xi_sqr
            };
            let projection = ex * kx + ey * ky + ez * kz;
            *phi_ijk *= strength
                * cutoff
                * (3.0 * projection * projection / k_sqr - 1.0);
        });

        ndifft_inplace_par(phi, &grid.x.fft, 0);
        ndifft_inplace_par(phi, &grid.y.fft, 1);
        ndifft_inplace_par(phi, &grid.z.fft, 2);

        Ok(())
    }
}
