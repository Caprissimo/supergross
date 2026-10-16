use ndarray::Zip;
use num_complex::Complex;

use crate::condensate::Condensate;
use crate::error::Result;
use crate::numerics::normalize_component;
use crate::system::System1D1C;

impl Condensate<System1D1C> {
    pub fn initialize_psi<F, R>(&mut self, init: F) -> Result<()>
    where
        F: Fn(f64) -> R + Sync,
        R: Into<Complex<f64>>,
    {
        Zip::from(&mut self.comps.c1.psi)
            .and(&self.grid.x.pos)
            .par_for_each(|psi, &x| *psi = init(x).into());

        normalize_component(
            &mut self.comps.c1.psi,
            self.grid.x.spacing,
            self.comps.c1.normalization,
        )
    }
}
