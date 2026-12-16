use ndarray::Zip;
use ndarray::parallel::prelude::*;
use ndrustfft::{ndfft_inplace_par, ndifft_inplace_par};
use num_complex::Complex;

use crate::condensate::Condensate;
use crate::dipolar::CUTOFF_EXPANSION_THRESHOLD;
use crate::error::Result;
use crate::numerics::{MIN_PAR_LEN, normalize_vector3};
use crate::system::System3D1C;

impl Condensate<System3D1C> {
    pub(crate) fn update_dipolar_potential_cpu(
        &mut self,
        time: f64,
    ) -> Result<()> {
        let Some(dipolar) = &self.dipolar_interaction else {
            return Ok(());
        };

        let strength = (dipolar.strength)(time);
        let (ex, ey, ez) =
            normalize_vector3("direction", (dipolar.direction)(time))?;
        let phi = self.workspace.cpu2.as_mut().unwrap();
        Zip::from(phi.view_mut())
            .and(&self.comps.c1.psi)
            .into_par_iter()
            .with_min_len(MIN_PAR_LEN)
            .for_each(|(phi_ijk, psi_ijk)| {
                *phi_ijk = Complex::new(psi_ijk.norm_sqr(), 0.0);
            });

        ndfft_inplace_par(phi, &self.grid.z.fft, 2);
        ndfft_inplace_par(phi, &self.grid.y.fft, 1);
        ndfft_inplace_par(phi, &self.grid.x.fft, 0);

        Zip::indexed(phi.view_mut())
            .into_par_iter()
            .with_min_len(MIN_PAR_LEN)
            .for_each(|((i, j, k), phi_ijk)| {
                let kx = self.grid.x.mom[i];
                let ky = self.grid.y.mom[j];
                let kz = self.grid.z.mom[k];
                let k_sqr = kx * kx + ky * ky + kz * kz;
                if k_sqr == 0.0 {
                    *phi_ijk = Complex::new(0.0, 0.0);
                    return;
                }

                let xi = dipolar.cutoff_radius * k_sqr.sqrt();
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

        ndifft_inplace_par(phi, &self.grid.x.fft, 0);
        ndifft_inplace_par(phi, &self.grid.y.fft, 1);
        ndifft_inplace_par(phi, &self.grid.z.fft, 2);

        Ok(())
    }
}
