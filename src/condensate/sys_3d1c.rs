use std::sync::Arc;

use ndarray::{Array3, ArrayView3};
use num_complex::Complex;

#[cfg(feature = "cuda")]
use crate::closure::Closure;
use crate::condensate::{Condensate, Slice};
use crate::error::Result;
use crate::system::System3D1C;

impl Condensate<System3D1C> {
    /// Returns the slice passed to [`set_slice`](Self::set_slice), or `None`
    /// if the slice is unset.
    pub fn slice(&self) -> Option<Slice> {
        self.slice
    }

    /// Sets the default coordinate plane for operations that use a two-dimensional
    /// slice.
    ///
    /// Monitors record this plane when
    /// [`record_order_parameter`](crate::MonitorConfig::record_order_parameter)
    /// is enabled. The default is initially unset. Operations that take an explicit
    /// slice use that argument independently of this setting.
    ///
    /// The position must be finite and within the sampled coordinates along
    /// the perpendicular axis. An invalid position leaves the previous setting intact.
    ///
    /// # Example
    ///
    /// Select the $xy$-plane at $z = 0$.
    ///
    /// ```no_run
    /// use supergross::Slice;
    /// # use supergross::{Condensate3D1C, CondensateConfig3D1C};
    /// # fn main() -> Result<(), supergross::SuperGrossError> {
    /// # let mut condensate = Condensate3D1C::new(CondensateConfig3D1C {
    /// #     grid_points_log2: (6, 6, 6),
    /// #     lengths: (16.0, 16.0, 16.0),
    /// #     normalization: 1.0,
    /// #     mass: 1.0,
    /// # })?;
    /// condensate.set_slice(Slice::Xy { z: 0.0 })?;
    /// # Ok(())
    /// # }
    /// ```
    pub fn set_slice(&mut self, slice: Slice) -> Result<()> {
        slice.axis_index(&self.grid)?;
        self.slice = Some(slice);

        Ok(())
    }

    /// Clears the slice set by [`set_slice`](Self::set_slice).
    pub fn clear_slice(&mut self) {
        self.slice = None;
    }

    /// Sets the external trap potential $V_{\mathrm{trap}}(\mathbf{r},t)$.
    ///
    /// The closure takes position $\mathbf{r}=(x,y,z)$ as a tuple and time $t$.
    /// The potential defaults to zero. Calling this again replaces the previous
    /// trap. When the `cuda` feature is enabled, wrap the Rust closure with
    /// [`closure!`](crate::closure!).
    ///
    /// # Example
    ///
    /// Set a time-independent isotropic harmonic trap.
    ///
    /// ```no_run
    /// use supergross::closure;
    /// # use supergross::{Condensate3D1C, CondensateConfig3D1C};
    /// # fn main() -> Result<(), supergross::SuperGrossError> {
    /// # let mut condensate = Condensate3D1C::new(CondensateConfig3D1C {
    /// #     grid_points_log2: (6, 6, 6),
    /// #     lengths: (16.0, 16.0, 16.0),
    /// #     normalization: 1.0,
    /// #     mass: 1.0,
    /// # })?;
    /// condensate.set_trap(closure!(|(x, y, z), _t| {
    ///     let omega = 1.0;
    ///     0.5 * omega * omega * (x * x + y * y + z * z)
    /// }));
    /// # Ok(())
    /// # }
    /// ```
    pub fn set_trap<F>(
        &mut self,
        #[cfg(feature = "cuda")] trap: Closure<F>,
        #[cfg(not(feature = "cuda"))] trap: F,
    ) where
        F: Fn((f64, f64, f64), f64) -> f64 + Send + Sync + 'static,
    {
        #[cfg(feature = "cuda")]
        let trap = {
            self.gpu.set_trap(&trap);
            trap.into_parts().0
        };

        self.comps.c1.v_ext = Arc::new(trap);
    }

    /// Sets the local interaction potential $V_{\mathrm{int}}(n,t)$ in the
    /// Gross-Pitaevskii equation.
    ///
    /// The closure takes density $n = |\psi(\mathbf{r},t)|^2$ and time $t$. The
    /// potential defaults to zero. Calling this again replaces the previous
    /// potential. When the `cuda` feature is enabled, wrap the Rust closure with
    /// [`closure!`](crate::closure!).
    ///
    /// # Example
    ///
    /// Set mean-field interactions with a time-independent coupling constant.
    ///
    /// ```no_run
    /// use supergross::closure;
    /// # use supergross::{Condensate3D1C, CondensateConfig3D1C};
    /// # fn main() -> Result<(), supergross::SuperGrossError> {
    /// # let mut condensate = Condensate3D1C::new(CondensateConfig3D1C {
    /// #     grid_points_log2: (6, 6, 6),
    /// #     lengths: (16.0, 16.0, 16.0),
    /// #     normalization: 1.0,
    /// #     mass: 1.0,
    /// # })?;
    /// let g = 1.0;
    /// condensate.set_interaction_gp(closure!(move |n, _t| g * n));
    /// # Ok(())
    /// # }
    /// ```
    pub fn set_interaction_gp<F>(
        &mut self,
        #[cfg(feature = "cuda")] interaction_gp: Closure<F>,
        #[cfg(not(feature = "cuda"))] interaction_gp: F,
    ) where
        F: Fn(f64, f64) -> f64 + Send + Sync + 'static,
    {
        #[cfg(feature = "cuda")]
        let interaction_gp = {
            self.gpu.set_interaction_gp(&interaction_gp);
            interaction_gp.into_parts().0
        };

        self.comps.c1.v_int = Arc::new(interaction_gp);
    }

    /// Sets the local interaction energy density $\mathcal{E}_{\mathrm{int}}(n,t)$
    /// used to calculate the interaction energy:
    ///
    /// $$
    /// E_{\mathrm{int}}(t) = \int d\mathbf{r}\\,\mathcal{E}_{\mathrm{int}}(n,t).
    /// $$
    ///
    /// The closure takes density $n = |\psi(\mathbf{r},t)|^2$ and time $t$. This
    /// is configured independently of the Gross-Pitaevskii interaction
    /// potential set by [`set_interaction_gp()`](#method.set_interaction_gp).
    /// The energy density defaults to zero. Calling this again replaces the
    /// previous energy density. When the `cuda` feature is enabled, wrap the
    /// Rust closure with [`closure!`](crate::closure!).
    ///
    /// # Example
    ///
    /// Set the mean-field interaction energy density with a time-independent
    /// coupling constant.
    ///
    /// ```no_run
    /// use supergross::closure;
    /// # use supergross::{Condensate3D1C, CondensateConfig3D1C};
    /// # fn main() -> Result<(), supergross::SuperGrossError> {
    /// # let mut condensate = Condensate3D1C::new(CondensateConfig3D1C {
    /// #     grid_points_log2: (6, 6, 6),
    /// #     lengths: (16.0, 16.0, 16.0),
    /// #     normalization: 1.0,
    /// #     mass: 1.0,
    /// # })?;
    /// let g = 1.0;
    /// condensate
    ///     .set_interaction_energy_density(closure!(move |n, _t| 0.5 * g * n * n));
    /// # Ok(())
    /// # }
    /// ```
    pub fn set_interaction_energy_density<F>(
        &mut self,
        #[cfg(feature = "cuda")] interaction_energy_density: Closure<F>,
        #[cfg(not(feature = "cuda"))] interaction_energy_density: F,
    ) where
        F: Fn(f64, f64) -> f64 + Send + Sync + 'static,
    {
        #[cfg(feature = "cuda")]
        let interaction_energy_density = {
            self.gpu
                .set_interaction_energy_density(&interaction_energy_density);
            interaction_energy_density.into_parts().0
        };

        self.comps.e_int = Arc::new(interaction_energy_density);
    }

    /// Returns a read-only view of the current order parameter $\psi(\mathbf{r})$.
    ///
    /// The view borrows the condensate; use
    /// [`order_parameter_owned()`](#method.order_parameter_owned) for a copy.
    ///
    /// With the `cuda` feature, returns an error if GPU synchronization is
    /// needed and fails.
    pub fn order_parameter(&mut self) -> Result<ArrayView3<'_, Complex<f64>>> {
        #[cfg(feature = "cuda")]
        self.sync_cpu()?;

        Ok(self.comps.c1.psi.view())
    }

    /// Returns an owned copy of the current order parameter $\psi(\mathbf{r})$.
    ///
    /// With the `cuda` feature, returns an error if GPU synchronization is
    /// needed and fails.
    pub fn order_parameter_owned(&mut self) -> Result<Array3<Complex<f64>>> {
        Ok(self.order_parameter()?.to_owned())
    }
}
