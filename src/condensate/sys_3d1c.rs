use std::sync::Arc;

use ndarray::{Array3, ArrayView3};
use num_complex::Complex;

#[cfg(feature = "cuda")]
use crate::closure::Closure;
use crate::condensate::Condensate;
use crate::error::Result;
use crate::system::System3D1C;

impl Condensate<System3D1C> {
    pub fn set_trap<F>(
        &mut self,
        #[cfg(feature = "cuda")] trap: Closure<F>,
        #[cfg(not(feature = "cuda"))] trap: F,
    ) where
        F: Fn((f64, f64, f64), f64) -> f64 + Send + Sync + 'static,
    {
        #[cfg(feature = "cuda")]
        let trap = {
            self.gpu.set_trap(&trap);
            trap.into_parts().0
        };

        self.comps.c1.v_ext = Arc::new(trap);
    }

    pub fn set_interaction_potential<F>(
        &mut self,
        #[cfg(feature = "cuda")] interaction_potential: Closure<F>,
        #[cfg(not(feature = "cuda"))] interaction_potential: F,
    ) where
        F: Fn(f64, f64) -> f64 + Send + Sync + 'static,
    {
        #[cfg(feature = "cuda")]
        let interaction_potential = {
            self.gpu.set_interaction_potential(&interaction_potential);
            interaction_potential.into_parts().0
        };

        self.comps.c1.v_int = Arc::new(interaction_potential);
    }

    pub fn set_interaction_energy_density<F>(
        &mut self,
        #[cfg(feature = "cuda")] interaction_energy_density: Closure<F>,
        #[cfg(not(feature = "cuda"))] interaction_energy_density: F,
    ) where
        F: Fn(f64, f64) -> f64 + Send + Sync + 'static,
    {
        #[cfg(feature = "cuda")]
        let interaction_energy_density = {
            self.gpu
                .set_interaction_energy_density(&interaction_energy_density);
            interaction_energy_density.into_parts().0
        };

        self.comps.e_int = Arc::new(interaction_energy_density);
    }

    pub fn order_parameter(&mut self) -> Result<ArrayView3<'_, Complex<f64>>> {
        #[cfg(feature = "cuda")]
        self.sync_cpu()?;

        Ok(self.comps.c1.psi.view())
    }

    pub fn order_parameter_owned(&mut self) -> Result<Array3<Complex<f64>>> {
        Ok(self.order_parameter()?.to_owned())
    }
}
