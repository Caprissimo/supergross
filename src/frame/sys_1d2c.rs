use std::sync::Arc;

use crate::condensate::Condensate;
use crate::error::Result;
use crate::frame::MovingFrame1D;
use crate::system::System1D2C;

impl Condensate<System1D2C> {
    /// Sets the moving-frame velocity $v(t)$ along $x$ for both components.
    ///
    /// `velocity` takes time $t$ and returns $v(t)$. The frame adds the term
    /// $-v(t)(-i\partial_x)$ to each Gross–Pitaevskii operator. Calling this
    /// again replaces the previous moving frame.
    ///
    /// [`ground_state()`](#method.ground_state) returns an error if a
    /// ground-state momentum constraint is also set.
    pub fn set_moving_frame<F>(&mut self, velocity: F) -> Result<()>
    where
        F: Fn(f64) -> f64 + Send + Sync + 'static,
    {
        self.frame = Some(MovingFrame1D {
            velocity: Arc::new(velocity),
        });

        Ok(())
    }

    /// Removes the moving frame.
    pub fn clear_moving_frame(&mut self) {
        self.frame = None;
    }
}
