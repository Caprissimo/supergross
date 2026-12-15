use std::sync::Arc;

use crate::condensate::Condensate;
use crate::error::Result;
use crate::frame::MovingFrame1D;
use crate::system::System1D2C;

impl Condensate<System1D2C> {
    /// Sets the moving-frame velocity $v(t)$ along $x$ for both components.
    ///
    /// `velocity` takes time $t$ and returns $v(t)$. The frame adds the term
    /// $-v(t)(-i\partial_x)$ to each Gross-Pitaevskii operator. Calling this
    /// again replaces the previous moving frame.
    ///
    /// [`ground_state()`](#method.ground_state) returns an error if a
    /// ground-state momentum constraint is also set.
    ///
    /// # Example
    ///
    /// Set a frame moving along the $x$-axis at a constant velocity.
    ///
    /// ```no_run
    /// # use supergross::{Condensate1D2C, CondensateConfig1D2C};
    /// # fn main() -> Result<(), supergross::SuperGrossError> {
    /// # let mut condensate = Condensate1D2C::new(CondensateConfig1D2C {
    /// #     grid_points_log2: 6,
    /// #     length: 16.0,
    /// #     normalization: (1.0, 1.0),
    /// #     mass: (1.0, 1.0),
    /// # })?;
    /// condensate.set_moving_frame(|_t| {
    ///     let velocity = 1.0;
    ///     velocity
    /// })?;
    /// # Ok(())
    /// # }
    /// ```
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
