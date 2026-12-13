use num_complex::Complex;

use super::helpers::{gaussian_modes_3d, initialize_psi_3d};
use crate::condensate::Condensate;
use crate::error::Result;
use crate::system::System3D1C;

impl Condensate<System3D1C> {
    pub(crate) fn initialize_psi_cpu<F, R>(&mut self, init: F) -> Result<()>
    where
        F: Fn((f64, f64, f64)) -> R + Sync,
        R: Into<Complex<f64>>,
    {
        initialize_psi_3d(
            &mut self.comps.c1.psi,
            &self.grid.x.pos,
            &self.grid.y.pos,
            &self.grid.z.pos,
            self.grid.dxdydz,
            self.comps.c1.normalization,
            init,
        )
    }

    pub(crate) fn initialize_psi_gaussian_modes_cpu(
        &mut self,
        omega: (f64, f64, f64),
        coefficients: &[f64],
    ) -> Result<()> {
        self.initialize_psi_cpu(gaussian_modes_3d(omega, coefficients))
    }
}
