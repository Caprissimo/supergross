use std::sync::Arc;

use ndarray::{Array2, ArrayView2};
use num_complex::Complex;

#[cfg(feature = "cuda")]
use crate::closure::Closure;
use crate::components::ComponentId;
use crate::condensate::Condensate;
use crate::error::Result;
use crate::system::System2D2C;

impl Condensate<System2D2C> {
    /// Sets the external trap potential $V_{\mathrm{trap},j}(\mathbf{r},t)$ for
    /// the selected component.
    ///
    /// The closure takes position $\mathbf{r}=(x,y)$ as a tuple and time $t$.
    /// The potential defaults to zero for each component. Calling this again
    /// replaces the previous trap for the selected component. When the `cuda`
    /// feature is enabled, wrap the Rust closure with
    /// [`closure!`](crate::closure!).
    ///
    /// # Example
    ///
    /// Set a time-independent isotropic harmonic trap for the first component.
    ///
    /// ```no_run
    /// use supergross::{ComponentId, closure};
    /// # use supergross::{Condensate2D2C, CondensateConfig2D2C};
    /// # fn main() -> Result<(), supergross::SuperGrossError> {
    /// # let mut condensate = Condensate2D2C::new(CondensateConfig2D2C {
    /// #     grid_points_log2: (6, 6),
    /// #     lengths: (16.0, 16.0),
    /// #     normalization: (1.0, 1.0),
    /// #     mass: (1.0, 1.0),
    /// # })?;
    /// condensate.set_trap(
    ///     ComponentId::First,
    ///     closure!(|(x, y), _t| {
    ///         let omega = 1.0;
    ///         0.5 * omega * omega * (x * x + y * y)
    ///     }),
    /// );
    /// # Ok(())
    /// # }
    /// ```
    pub fn set_trap<F>(
        &mut self,
        component: ComponentId,
        #[cfg(feature = "cuda")] trap: Closure<F>,
        #[cfg(not(feature = "cuda"))] trap: F,
    ) where
        F: Fn((f64, f64), f64) -> f64 + Send + Sync + 'static,
    {
        #[cfg(feature = "cuda")]
        let trap = {
            self.gpu.set_trap(component, &trap);
            trap.into_parts().0
        };

        match component {
            ComponentId::First => self.comps.c1.v_ext = Arc::new(trap),
            ComponentId::Second => self.comps.c2.v_ext = Arc::new(trap),
        }
    }

    /// Sets the local interaction potential $V_{\mathrm{int},j}(n_1,n_2,t)$ for
    /// the selected component in the Gross-Pitaevskii equations.
    ///
    /// The closure takes densities $(n_1,n_2)$ as a tuple and time $t$, where
    /// $n_j = |\psi_j(\mathbf{r},t)|^2$. The potential defaults to zero for each
    /// component. Calling this again replaces the previous potential for the
    /// selected component. When the `cuda` feature is enabled, wrap the Rust
    /// closure with [`closure!`](crate::closure!).
    ///
    /// # Example
    ///
    /// Set mean-field interactions with time-independent coupling constants.
    ///
    /// ```no_run
    /// use supergross::{ComponentId, closure};
    /// # use supergross::{Condensate2D2C, CondensateConfig2D2C};
    /// # fn main() -> Result<(), supergross::SuperGrossError> {
    /// # let mut condensate = Condensate2D2C::new(CondensateConfig2D2C {
    /// #     grid_points_log2: (6, 6),
    /// #     lengths: (16.0, 16.0),
    /// #     normalization: (1.0, 1.0),
    /// #     mass: (1.0, 1.0),
    /// # })?;
    /// let g11 = 1.0;
    /// let g12 = 1.0;
    /// let g22 = 1.0;
    /// condensate.set_interaction_gp(
    ///     ComponentId::First,
    ///     closure!(move |(n1, n2), _t| g11 * n1 + g12 * n2),
    /// );
    /// condensate.set_interaction_gp(
    ///     ComponentId::Second,
    ///     closure!(move |(n1, n2), _t| g12 * n1 + g22 * n2),
    /// );
    /// # Ok(())
    /// # }
    /// ```
    pub fn set_interaction_gp<F>(
        &mut self,
        component: ComponentId,
        #[cfg(feature = "cuda")] interaction_gp: Closure<F>,
        #[cfg(not(feature = "cuda"))] interaction_gp: F,
    ) where
        F: Fn((f64, f64), f64) -> f64 + Send + Sync + 'static,
    {
        #[cfg(feature = "cuda")]
        let interaction_gp = {
            self.gpu.set_interaction_gp(component, &interaction_gp);
            interaction_gp.into_parts().0
        };

        match component {
            ComponentId::First => {
                self.comps.c1.v_int = Arc::new(interaction_gp)
            }
            ComponentId::Second => {
                self.comps.c2.v_int = Arc::new(interaction_gp)
            }
        }
    }

    /// Sets the local interaction energy density
    /// $\mathcal{E}_{\mathrm{int}}(n_1,n_2,t)$ used to calculate the interaction
    /// energy:
    ///
    /// $$
    /// E_{\mathrm{int}}(t) = \int d\mathbf{r}\\,\mathcal{E}_{\mathrm{int}}(n_1,n_2,t).
    /// $$
    ///
    /// The closure takes densities $(n_1,n_2)$ as a tuple and time $t$, where
    /// $n_j = |\psi_j(\mathbf{r},t)|^2$. This is configured independently of the
    /// Gross-Pitaevskii interaction potentials set by
    /// [`set_interaction_gp()`](#method.set_interaction_gp).
    /// The energy density defaults to zero. Calling this again replaces the
    /// previous energy density. When the `cuda` feature is enabled, wrap the
    /// Rust closure with [`closure!`](crate::closure!).
    ///
    /// # Example
    ///
    /// Set the mean-field interaction energy density with time-independent
    /// coupling constants.
    ///
    /// ```no_run
    /// use supergross::closure;
    /// # use supergross::{Condensate2D2C, CondensateConfig2D2C};
    /// # fn main() -> Result<(), supergross::SuperGrossError> {
    /// # let mut condensate = Condensate2D2C::new(CondensateConfig2D2C {
    /// #     grid_points_log2: (6, 6),
    /// #     lengths: (16.0, 16.0),
    /// #     normalization: (1.0, 1.0),
    /// #     mass: (1.0, 1.0),
    /// # })?;
    /// let g11 = 1.0;
    /// let g12 = 1.0;
    /// let g22 = 1.0;
    /// condensate.set_interaction_energy_density(closure!(move |(n1, n2), _t| {
    ///     0.5 * g11 * n1 * n1 + 0.5 * g22 * n2 * n2 + g12 * n1 * n2
    /// }));
    /// # Ok(())
    /// # }
    /// ```
    pub fn set_interaction_energy_density<F>(
        &mut self,
        #[cfg(feature = "cuda")] interaction_energy_density: Closure<F>,
        #[cfg(not(feature = "cuda"))] interaction_energy_density: F,
    ) where
        F: Fn((f64, f64), f64) -> f64 + Send + Sync + 'static,
    {
        #[cfg(feature = "cuda")]
        let interaction_energy_density = {
            self.gpu
                .set_interaction_energy_density(&interaction_energy_density);
            interaction_energy_density.into_parts().0
        };

        self.comps.e_int = Arc::new(interaction_energy_density);
    }

    /// Returns a read-only view of the selected component's current order
    /// parameter $\psi_j(\mathbf{r})$.
    ///
    /// The view borrows the condensate; use
    /// [`order_parameter_owned()`](#method.order_parameter_owned) for a copy.
    ///
    /// With the `cuda` feature, returns an error if GPU synchronization is
    /// needed and fails.
    pub fn order_parameter(
        &mut self,
        component: ComponentId,
    ) -> Result<ArrayView2<'_, Complex<f64>>> {
        #[cfg(feature = "cuda")]
        self.sync_cpu()?;

        Ok(match component {
            ComponentId::First => self.comps.c1.psi.view(),
            ComponentId::Second => self.comps.c2.psi.view(),
        })
    }

    /// Returns an owned copy of the selected component's current order
    /// parameter $\psi_j(\mathbf{r})$.
    ///
    /// With the `cuda` feature, returns an error if GPU synchronization is
    /// needed and fails.
    pub fn order_parameter_owned(
        &mut self,
        component: ComponentId,
    ) -> Result<Array2<Complex<f64>>> {
        Ok(self.order_parameter(component)?.to_owned())
    }
}
