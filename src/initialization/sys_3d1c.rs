use num_complex::Complex;

use super::helpers::initialize_psi_3d;
use crate::condensate::Condensate;
use crate::error::Result;
use crate::system::System3D1C;

impl Condensate<System3D1C> {
    pub fn initialize_psi<F, R>(&mut self, init: F) -> Result<()>
    where
        F: Fn((f64, f64, f64)) -> R + Sync,
        R: Into<Complex<f64>>,
    {
        #[cfg(feature = "cuda")]
        self.gpu.state.dirty_cpu();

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
}
