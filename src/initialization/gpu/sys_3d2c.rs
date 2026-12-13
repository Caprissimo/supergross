use num_complex::Complex;

use super::helpers::{initialize_psi_3d, initialize_psi_gaussian_modes_3d};
use crate::closure::Closure;
use crate::components::ComponentId;
use crate::condensate::Condensate;
use crate::error::Result;
use crate::system::System3D2C;

impl Condensate<System3D2C> {
    pub(crate) fn initialize_psi_gpu<F, R>(
        &mut self,
        component: ComponentId,
        init: Closure<F>,
    ) -> Result<()>
    where
        F: Fn((f64, f64, f64)) -> R + Sync,
        R: Into<Complex<f64>>,
    {
        let (component, target_unweighted_norm) = match component {
            ComponentId::First => {
                (&mut self.gpu.comps.c1, self.comps.c1.target_unweighted_norm)
            }
            ComponentId::Second => {
                (&mut self.gpu.comps.c2, self.comps.c2.target_unweighted_norm)
            }
        };
        initialize_psi_3d(
            &mut component.psi,
            &self.gpu.grid,
            self.grid.y.size_pow,
            self.grid.z.size_pow,
            target_unweighted_norm,
            &mut self.gpu.state,
            &init,
            &self.gpu.kernels.general,
        )
    }

    pub(crate) fn initialize_psi_gaussian_modes_gpu(
        &mut self,
        component: ComponentId,
        omega: (f64, f64, f64),
        coefficients: &[f64],
    ) -> Result<()> {
        let (component, target_unweighted_norm) = match component {
            ComponentId::First => {
                (&mut self.gpu.comps.c1, self.comps.c1.target_unweighted_norm)
            }
            ComponentId::Second => {
                (&mut self.gpu.comps.c2, self.comps.c2.target_unweighted_norm)
            }
        };
        initialize_psi_gaussian_modes_3d(
            &mut component.psi,
            &self.gpu.grid,
            self.grid.y.size_pow,
            self.grid.z.size_pow,
            target_unweighted_norm,
            &mut self.gpu.state,
            omega,
            coefficients,
            &self.gpu.kernels.general,
        )
    }
}
