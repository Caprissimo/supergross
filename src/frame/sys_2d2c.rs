use std::sync::Arc;

use crate::condensate::Condensate;
use crate::error::Result;
use crate::frame::RotatingFrame2D;
use crate::system::System2D2C;

impl Condensate<System2D2C> {
    /// Sets the rotating-frame angular velocity $\Omega(t)$ about the $z$-axis
    /// for both components.
    ///
    /// `omega` takes time $t$ and returns $\Omega(t)$. The frame adds the term
    /// $-\Omega(t)L_z$ to each Gross-Pitaevskii operator. Calling this again
    /// replaces the previous rotating frame.
    ///
    /// [`ground_state()`](#method.ground_state) returns an error if a
    /// ground-state angular-momentum constraint is also set.
    ///
    /// With the `cuda` feature, returns an error if rotation kernel setup fails.
    ///
    /// # Example
    ///
    /// Set a frame rotating about the $z$-axis at a constant angular frequency.
    ///
    /// ```no_run
    /// # use supergross::{Condensate2D2C, CondensateConfig2D2C};
    /// # fn main() -> Result<(), supergross::SuperGrossError> {
    /// # let mut condensate = Condensate2D2C::new(CondensateConfig2D2C {
    /// #     grid_points_log2: (6, 6),
    /// #     lengths: (16.0, 16.0),
    /// #     normalization: (1.0, 1.0),
    /// #     mass: (1.0, 1.0),
    /// # })?;
    /// condensate.set_rotating_frame(|_t| {
    ///     let rotation_frequency = 1.0;
    ///     rotation_frequency
    /// })?;
    /// # Ok(())
    /// # }
    /// ```
    pub fn set_rotating_frame<F>(&mut self, omega: F) -> Result<()>
    where
        F: Fn(f64) -> f64 + Send + Sync + 'static,
    {
        #[cfg(feature = "cuda")]
        {
            self.ensure_rotation_kernels()?;
            self.ensure_rotation_complex_kernels()?;
        }

        self.frame = Some(RotatingFrame2D {
            omega: Arc::new(omega),
        });

        Ok(())
    }

    /// Removes the rotating frame.
    pub fn clear_rotating_frame(&mut self) {
        self.frame = None;
    }
}
