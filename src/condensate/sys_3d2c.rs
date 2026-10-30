use std::sync::Arc;

use ndarray::{Array3, ArrayView3};
use num_complex::Complex;

#[cfg(feature = "cuda")]
use crate::closure::Closure;
use crate::components::ComponentId;
use crate::condensate::Condensate;
use crate::error::Result;
use crate::system::System3D2C;

impl Condensate<System3D2C> {
    pub fn set_trap<F>(
        &mut self,
        component: ComponentId,
        #[cfg(feature = "cuda")] trap: Closure<F>,
        #[cfg(not(feature = "cuda"))] trap: F,
    ) where
        F: Fn((f64, f64, f64), f64) -> f64 + Send + Sync + 'static,
    {
        #[cfg(feature = "cuda")]
        let trap = {
            self.gpu.set_trap(component, &trap);
            trap.into_parts().0
        };

        match component {
            ComponentId::First => self.comps.c1.v_ext = Arc::new(trap),
            ComponentId::Second => self.comps.c2.v_ext = Arc::new(trap),
        }
    }

    pub fn set_interaction_potential<F>(
        &mut self,
        component: ComponentId,
        #[cfg(feature = "cuda")] interaction_potential: Closure<F>,
        #[cfg(not(feature = "cuda"))] interaction_potential: F,
    ) where
        F: Fn((f64, f64), f64) -> f64 + Send + Sync + 'static,
    {
        #[cfg(feature = "cuda")]
        let interaction_potential = {
            self.gpu
                .set_interaction_potential(component, &interaction_potential);
            interaction_potential.into_parts().0
        };

        match component {
            ComponentId::First => {
                self.comps.c1.v_int = Arc::new(interaction_potential)
            }
            ComponentId::Second => {
                self.comps.c2.v_int = Arc::new(interaction_potential)
            }
        }
    }

    pub fn set_interaction_energy_density<F>(
        &mut self,
        #[cfg(feature = "cuda")] interaction_energy_density: Closure<F>,
        #[cfg(not(feature = "cuda"))] interaction_energy_density: F,
    ) where
        F: Fn((f64, f64), f64) -> f64 + Send + Sync + 'static,
    {
        #[cfg(feature = "cuda")]
        let interaction_energy_density = {
            self.gpu
                .set_interaction_energy_density(&interaction_energy_density);
            interaction_energy_density.into_parts().0
        };

        self.comps.e_int = Arc::new(interaction_energy_density);
    }

    pub fn order_parameter(
        &mut self,
        component: ComponentId,
    ) -> Result<ArrayView3<'_, Complex<f64>>> {
        #[cfg(feature = "cuda")]
        self.sync_cpu()?;

        Ok(match component {
            ComponentId::First => self.comps.c1.psi.view(),
            ComponentId::Second => self.comps.c2.psi.view(),
        })
    }

    pub fn order_parameter_owned(
        &mut self,
        component: ComponentId,
    ) -> Result<Array3<Complex<f64>>> {
        Ok(self.order_parameter(component)?.to_owned())
    }
}
