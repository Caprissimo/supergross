use std::sync::Arc;

use crate::condensate::Condensate;
use crate::error::Result;
use crate::system::System2D1C;

pub struct Frame2D1C {
    pub(crate) omega: Arc<dyn Fn(f64) -> f64 + Send + Sync>,
}

impl Condensate<System2D1C> {
    pub fn set_rotating_frame<F>(&mut self, omega: F) -> Result<()>
    where
        F: Fn(f64) -> f64 + Send + Sync + 'static,
    {
        #[cfg(feature = "cuda")]
        self.gpu.kernels.ensure_rotation(&self.gpu.state.context)?;

        self.frame = Some(Frame2D1C {
            omega: Arc::new(omega),
        });

        Ok(())
    }

    pub fn clear_rotating_frame(&mut self) {
        self.frame = None;
    }
}
