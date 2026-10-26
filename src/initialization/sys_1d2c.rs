use num_complex::Complex;

use super::helpers::initialize_psi_1d;
use crate::components::ComponentId;
use crate::condensate::Condensate;
use crate::error::Result;
use crate::system::System1D2C;

impl Condensate<System1D2C> {
    pub fn initialize_psi<F, R>(
        &mut self,
        component: ComponentId,
        init: F,
    ) -> Result<()>
    where
        F: Fn(f64) -> R + Sync,
        R: Into<Complex<f64>>,
    {
        #[cfg(feature = "cuda")]
        self.sync_cpu()?;
        #[cfg(feature = "cuda")]
        self.gpu.state.dirty_cpu();

        let component = match component {
            ComponentId::First => &mut self.comps.c1,
            ComponentId::Second => &mut self.comps.c2,
        };

        initialize_psi_1d(
            &mut component.psi,
            &self.grid.x.pos,
            self.grid.x.spacing,
            component.normalization,
            init,
        )
    }
}
