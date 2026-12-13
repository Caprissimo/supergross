use num_complex::Complex;

use super::helpers::{gaussian_modes_2d, initialize_psi_2d};
use crate::components::ComponentId;
use crate::condensate::Condensate;
use crate::error::Result;
use crate::system::System2D2C;

impl Condensate<System2D2C> {
    pub(crate) fn initialize_psi_cpu<F, R>(
        &mut self,
        component: ComponentId,
        init: F,
    ) -> Result<()>
    where
        F: Fn((f64, f64)) -> R + Sync,
        R: Into<Complex<f64>>,
    {
        let component = match component {
            ComponentId::First => &mut self.comps.c1,
            ComponentId::Second => &mut self.comps.c2,
        };

        initialize_psi_2d(
            &mut component.psi,
            &self.grid.x.pos,
            &self.grid.y.pos,
            self.grid.dxdy,
            component.normalization,
            init,
        )
    }

    pub(crate) fn initialize_psi_gaussian_modes_cpu(
        &mut self,
        component: ComponentId,
        omega: (f64, f64),
        coefficients: &[f64],
    ) -> Result<()> {
        self.initialize_psi_cpu(
            component,
            gaussian_modes_2d(omega, coefficients),
        )
    }
}
