use std::sync::Arc;

use crate::condensate::Condensate;
use crate::error::Result;
use crate::system::System2D1C;

pub struct Frame2D1C {
    pub(crate) omega_z: Arc<dyn Fn(f64) -> f64 + Send + Sync>,
}

impl Condensate<System2D1C> {
    pub fn set_rotating_frame<F>(&mut self, omega_z: F) -> Result<()>
    where
        F: Fn(f64) -> f64 + Send + Sync + 'static,
    {
        self.frame = Some(Frame2D1C {
            omega_z: Arc::new(omega_z),
        });

        Ok(())
    }

    pub fn clear_rotating_frame(&mut self) {
        self.frame = None;
    }
}
