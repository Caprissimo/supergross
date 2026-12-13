use num_complex::Complex;

use super::helpers::{gaussian_modes_1d, initialize_psi_1d};
use crate::condensate::Condensate;
use crate::error::Result;
use crate::system::System1D1C;

impl Condensate<System1D1C> {
    pub(crate) fn initialize_psi_cpu<F, R>(&mut self, init: F) -> Result<()>
    where
        F: Fn(f64) -> R + Sync,
        R: Into<Complex<f64>>,
    {
        initialize_psi_1d(
            &mut self.comps.c1.psi,
            &self.grid.x.pos,
            self.grid.x.spacing,
            self.comps.c1.normalization,
            init,
        )
    }

    pub(crate) fn initialize_psi_gaussian_modes_cpu(
        &mut self,
        omega: f64,
        coefficients: &[f64],
    ) -> Result<()> {
        self.initialize_psi_cpu(gaussian_modes_1d(
            self.grid.x.length,
            omega,
            coefficients,
        ))
    }
}
