use std::sync::Arc;

use crate::condensate::Condensate;
use crate::error::Result;
use crate::frame::MovingFrame1D;
use crate::system::System1D2C;

impl Condensate<System1D2C> {
    pub fn set_moving_frame<F>(&mut self, velocity: F) -> Result<()>
    where
        F: Fn(f64) -> f64 + Send + Sync + 'static,
    {
        self.frame = Some(MovingFrame1D {
            velocity: Arc::new(velocity),
        });

        Ok(())
    }

    pub fn clear_moving_frame(&mut self) {
        self.frame = None;
    }
}
