use num_complex::Complex;

use super::helpers::{initialize_psi_3d, initialize_psi_gaussian_modes_3d};
use crate::closure::Closure;
use crate::condensate::Condensate;
use crate::error::Result;
use crate::system::System3D1C;

impl Condensate<System3D1C> {
    pub(crate) fn initialize_psi_gpu<F, R>(
        &mut self,
        init: Closure<F>,
    ) -> Result<()>
    where
        F: Fn((f64, f64, f64)) -> R + Sync,
        R: Into<Complex<f64>>,
    {
        initialize_psi_3d(
            &mut self.gpu.comps.c1.psi,
            &self.gpu.grid,
            self.grid.y.size_pow,
            self.grid.z.size_pow,
            self.comps.c1.target_unweighted_norm,
            &mut self.gpu.state,
            &init,
            &self.gpu.kernels.general,
        )
    }

    pub(crate) fn initialize_psi_gaussian_modes_gpu(
        &mut self,
        omega: (f64, f64, f64),
        coefficients: &[f64],
    ) -> Result<()> {
        initialize_psi_gaussian_modes_3d(
            &mut self.gpu.comps.c1.psi,
            &self.gpu.grid,
            self.grid.y.size_pow,
            self.grid.z.size_pow,
            self.comps.c1.target_unweighted_norm,
            &mut self.gpu.state,
            omega,
            coefficients,
            &self.gpu.kernels.general,
        )
    }
}
