use std::sync::Arc;

use crate::condensate::Condensate;
use crate::error::Result;
use crate::frame::RotatingFrame3D;
use crate::system::System3D2C;

impl Condensate<System3D2C> {
    /// Sets the rotating-frame angular velocity $\boldsymbol{\Omega}(t)$ for
    /// both components.
    ///
    /// `omega` takes time $t$ and returns the angular-velocity components
    /// $(\Omega_x, \Omega_y, \Omega_z)$. The frame adds the term
    /// $-\boldsymbol{\Omega}(t)\cdot\mathbf{L}$ to each Gross–Pitaevskii
    /// operator. Calling this again replaces the previous rotating frame.
    ///
    /// [`ground_state()`](#method.ground_state) returns an error if a
    /// ground-state angular-momentum constraint is also set.
    ///
    /// With the `cuda` feature, returns an error if rotation kernel setup fails.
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

    /// Removes the rotating frame.
    pub fn clear_rotating_frame(&mut self) {
        self.frame = None;
    }
}
