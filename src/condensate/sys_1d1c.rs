use std::sync::Arc;

use ndarray::{Array1, ArrayView1};
use num_complex::Complex;

#[cfg(feature = "cuda")]
use crate::closure::Closure;
use crate::condensate::Condensate;
use crate::error::Result;
use crate::system::System1D1C;

impl Condensate<System1D1C> {
    /// Sets the external trap potential $V_{\mathrm{trap}}(x,t)$.
    ///
    /// The closure takes position $x$ and time $t$. The potential defaults to
    /// zero. Calling this again replaces the previous trap.
    /// When the `cuda` feature is enabled, wrap the Rust closure with
    /// [`closure!`](crate::closure!).
    ///
    /// # Example
    ///
    /// Set a time-independent harmonic trap.
    ///
    /// ```no_run
    /// use supergross::closure;
    /// # use supergross::{Condensate1D1C, CondensateConfig1D1C};
    /// # fn main() -> Result<(), supergross::SuperGrossError> {
    /// # let mut condensate = Condensate1D1C::new(CondensateConfig1D1C {
    /// #     grid_points_log2: 6,
    /// #     length: 16.0,
    /// #     normalization: 1.0,
    /// #     mass: 1.0,
    /// # })?;
    /// condensate.set_trap(closure!(|x, _t| {
    ///     let omega = 1.0;
    ///     0.5 * omega * omega * x * x
    /// }));
    /// # Ok(())
    /// # }
    /// ```
    pub fn set_trap<F>(
        &mut self,
        #[cfg(feature = "cuda")] trap: Closure<F>,
        #[cfg(not(feature = "cuda"))] trap: F,
    ) where
        F: Fn(f64, f64) -> f64 + Send + Sync + 'static,
    {
        #[cfg(feature = "cuda")]
        let trap = {
            self.gpu.set_trap(&trap);
            trap.into_parts().0
        };

        self.comps.c1.v_ext = Arc::new(trap);
    }

    /// Sets the local interaction potential $V_{\mathrm{int}}(n,t)$ in the
    /// Gross–Pitaevskii equation.
    ///
    /// The closure takes density $n = |\psi(x,t)|^2$ and time $t$. The potential
    /// defaults to zero. Calling this again replaces the previous potential.
    /// When the `cuda` feature is enabled, wrap the Rust closure with
    /// [`closure!`](crate::closure!).
    ///
    /// # Example
    ///
    /// Set mean-field interactions with a time-independent coupling constant.
    ///
    /// ```no_run
    /// use supergross::closure;
    /// # use supergross::{Condensate1D1C, CondensateConfig1D1C};
    /// # fn main() -> Result<(), supergross::SuperGrossError> {
    /// # let mut condensate = Condensate1D1C::new(CondensateConfig1D1C {
    /// #     grid_points_log2: 6,
    /// #     length: 16.0,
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
    /// E_{\mathrm{int}}(t) = \int dx\\,\mathcal{E}_{\mathrm{int}}(n,t).
    /// $$
    ///
    /// The closure takes density $n = |\psi(x,t)|^2$ and time $t$. This is
    /// configured independently of the Gross–Pitaevskii interaction potential
    /// set by [`set_interaction_gp()`](#method.set_interaction_gp).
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
    /// # use supergross::{Condensate1D1C, CondensateConfig1D1C};
    /// # fn main() -> Result<(), supergross::SuperGrossError> {
    /// # let mut condensate = Condensate1D1C::new(CondensateConfig1D1C {
    /// #     grid_points_log2: 6,
    /// #     length: 16.0,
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

    /// Returns a read-only view of the current order parameter $\psi(x)$.
    ///
    /// The view borrows the condensate; use
    /// [`order_parameter_owned()`](#method.order_parameter_owned) for a copy.
    ///
    /// With the `cuda` feature, returns an error if GPU synchronization is
    /// needed and fails.
    pub fn order_parameter(&mut self) -> Result<ArrayView1<'_, Complex<f64>>> {
        #[cfg(feature = "cuda")]
        self.sync_cpu()?;

        Ok(self.comps.c1.psi.view())
    }

    /// Returns an owned copy of the current order parameter $\psi(x)$.
    ///
    /// With the `cuda` feature, returns an error if GPU synchronization is
    /// needed and fails.
    pub fn order_parameter_owned(&mut self) -> Result<Array1<Complex<f64>>> {
        Ok(self.order_parameter()?.to_owned())
    }
}
