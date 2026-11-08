use std::sync::Arc;

#[cfg(feature = "cuda")]
use super::gpu::FrameKernels2D1C;
use crate::condensate::Condensate;
use crate::error::Result;
use crate::system::System2D1C;

pub struct Frame2D1C {
    pub(crate) omega: Arc<dyn Fn(f64) -> f64 + Send + Sync>,

    #[cfg(feature = "cuda")]
    pub(crate) kernels: FrameKernels2D1C,
}

impl Condensate<System2D1C> {
    pub fn set_rotating_frame<F>(&mut self, omega: F) -> Result<()>
    where
        F: Fn(f64) -> f64 + Send + Sync + 'static,
    {
        self.frame = Some(Frame2D1C {
            omega: Arc::new(omega),
            #[cfg(feature = "cuda")]
            kernels: FrameKernels2D1C::compile(&self.gpu.state.context)?,
        });

        Ok(())
    }

    pub fn clear_rotating_frame(&mut self) {
        self.frame = None;
    }
}
