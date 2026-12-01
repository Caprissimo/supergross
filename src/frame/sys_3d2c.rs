use std::sync::Arc;

use crate::condensate::Condensate;
use crate::error::Result;
use crate::frame::RotatingFrame3D;
use crate::system::System3D2C;

impl Condensate<System3D2C> {
    pub fn set_rotating_frame<F>(&mut self, omega: F) -> Result<()>
    where
        F: Fn(f64) -> (f64, f64, f64) + Send + Sync + 'static,
    {
        #[cfg(feature = "cuda")]
        {
            self.ensure_rotation_kernels()?;
            self.ensure_rotation_complex_kernels()?;
        }

        self.frame = Some(RotatingFrame3D {
            omega: Arc::new(omega),
        });

        Ok(())
    }

    pub fn clear_rotating_frame(&mut self) {
        self.frame = None;
    }
}
