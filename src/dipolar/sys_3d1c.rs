use std::sync::Arc;

#[cfg(feature = "cuda")]
use cudarc::cufft::sys::double2;
#[cfg(feature = "cuda")]
use cudarc::driver::CudaSlice;
use ndarray::Array3;
use num_complex::Complex;

#[cfg(feature = "cuda")]
use super::gpu::DipolarKernels3D1C;
use crate::condensate::Condensate;
use crate::error::Result;
use crate::system::System3D1C;

pub(crate) const CUTOFF_EXPANSION_THRESHOLD: f64 = 0.1;

pub struct DipolarInteraction3D1C {
    pub(crate) strength: Arc<dyn Fn(f64) -> f64 + Send + Sync>,
    pub(crate) direction: Arc<dyn Fn(f64) -> (f64, f64, f64) + Send + Sync>,
    pub(crate) cutoff_radius: f64,
    pub(crate) workspace_cpu: Array3<Complex<f64>>,

    #[cfg(feature = "cuda")]
    pub(crate) workspace_gpu: CudaSlice<double2>,
    #[cfg(feature = "cuda")]
    pub(crate) kernels: DipolarKernels3D1C,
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
        let grid = &self.grid;
        self.dipolar_interaction = Some(DipolarInteraction3D1C {
            strength: Arc::new(strength),
            direction: Arc::new(direction),
            cutoff_radius: 0.5
                * grid.x.length.min(grid.y.length).min(grid.z.length),
            workspace_cpu: Array3::zeros((
                grid.x.size,
                grid.y.size,
                grid.z.size,
            )),
            #[cfg(feature = "cuda")]
            workspace_gpu: self
                .gpu
                .state
                .stream
                .alloc_zeros(self.comps.c1.psi.len())?,
            #[cfg(feature = "cuda")]
            kernels: DipolarKernels3D1C::compile(&self.gpu.state.context)?,
        });

        #[cfg(feature = "cuda")]
        self.gpu.state.kernels.invalidate_kernels();

        Ok(())
    }

    pub fn clear_dipolar_interaction(&mut self) {
        self.dipolar_interaction = None;
        #[cfg(feature = "cuda")]
        self.gpu.state.kernels.invalidate_kernels();
    }
}
