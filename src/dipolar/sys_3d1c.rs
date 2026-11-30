use std::sync::Arc;

use crate::condensate::Condensate;
use crate::error::Result;
use crate::system::System3D1C;

pub(crate) const CUTOFF_EXPANSION_THRESHOLD: f64 = 0.1;

pub struct DipolarInteraction3D1C {
    pub(crate) strength: Arc<dyn Fn(f64) -> f64 + Send + Sync>,
    pub(crate) direction: Arc<dyn Fn(f64) -> (f64, f64, f64) + Send + Sync>,
    pub(crate) cutoff_radius: f64,
}

impl Condensate<System3D1C> {
    // TODO: Describe properly g_dd convention used
    pub fn set_dipolar_interaction<F, G>(
        &mut self,
        strength: F,
        direction: G,
    ) -> Result<()>
    where
        F: Fn(f64) -> f64 + Send + Sync + 'static,
        G: Fn(f64) -> (f64, f64, f64) + Send + Sync + 'static,
    {
        #[cfg(feature = "cuda")]
        self.gpu.kernels.ensure_dipolar(&self.gpu.state.context)?;

        self.workspace.ensure_cpu2();
        let grid = &self.grid;
        self.dipolar_interaction = Some(DipolarInteraction3D1C {
            strength: Arc::new(strength),
            direction: Arc::new(direction),
            cutoff_radius: 0.5
                * grid.x.length.min(grid.y.length).min(grid.z.length),
        });

        #[cfg(feature = "cuda")]
        self.gpu.kernels.invalidate_potential_kernels();

        Ok(())
    }

    pub fn clear_dipolar_interaction(&mut self) {
        self.dipolar_interaction = None;
        self.workspace.clear_cpu2();
        #[cfg(feature = "cuda")]
        self.gpu.kernels.invalidate_potential_kernels();
    }
}
