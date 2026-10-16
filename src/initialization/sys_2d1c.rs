use ndarray::Zip;
use num_complex::Complex;

use crate::condensate::Condensate;
use crate::error::Result;
use crate::numerics::normalize_component;
use crate::system::System2D1C;

impl Condensate<System2D1C> {
    pub fn initialize_psi<F, R>(&mut self, init: F) -> Result<()>
    where
        F: Fn((f64, f64)) -> R + Sync,
        R: Into<Complex<f64>>,
    {
        let x_pos = &self.grid.x.pos;
        let y_pos = &self.grid.y.pos;
        Zip::indexed(&mut self.comps.c1.psi).par_for_each(|(i, j), psi| {
            *psi = init((x_pos[i], y_pos[j])).into()
        });

        normalize_component(
            &mut self.comps.c1.psi,
            self.grid.dxdy,
            self.comps.c1.normalization,
        )
    }
}
