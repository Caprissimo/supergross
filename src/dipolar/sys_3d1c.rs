use std::sync::Arc;

use crate::condensate::Condensate;
use crate::error::Result;
use crate::system::System3D1C;

pub(crate) const CUTOFF_EXPANSION_THRESHOLD: f64 = 0.1;

pub struct DipolarInteraction3D1C {
    pub(crate) strength: Arc<dyn Fn(f64) -> f64 + Send + Sync>,
    pub(crate) direction: Arc<dyn Fn(f64) -> (f64, f64, f64) + Send + Sync>,
    pub(crate) cutoff_radius: f64,
}

impl Condensate<System3D1C> {
    /// Sets the dipolar interaction $V_{\mathrm{dd}}$ for
    /// [`Condensate3D1C`](crate::Condensate3D1C), given by
    ///
    /// $$
    /// V\_{\mathrm{dd}}(\mathbf{r},t) = \int d\mathbf{r}^{\prime}\\,U\_{\mathrm{dd}}(\mathbf{r}-\mathbf{r}^{\prime},t)n(\mathbf{r}^{\prime},t),
    /// $$
    ///
    /// $$
    /// U\_{\mathrm{dd}}(\mathbf{r},t) = \frac{3g\_{\mathrm{dd}}(t)}{4\pi|\mathbf{r}|^3}\left[1-3\frac{(\mathbf{e}(t)\cdot\mathbf{r})^2}{|\mathbf{r}|^2}\right],
    /// $$
    ///
    /// where $n(\mathbf{r},t)=|\psi(\mathbf{r},t)|^2$.
    ///
    /// The `strength` and `direction` closures take time $t$ and specify the
    /// coupling $g_{\mathrm{dd}}(t)$ and dipole direction $\mathbf{e}(t)$,
    /// respectively. The direction is normalized when evaluated.
    ///
    /// The dipolar interaction is cut off outside a sphere whose radius is half
    /// the shortest box length. Calling this again replaces the previous
    /// interaction. Use [`clear_interaction_dipolar()`](#method.clear_interaction_dipolar)
    /// to remove it.
    ///
    /// The dipolar interaction is disabled by default. Enabling it increases
    /// runtime for ground-state computation, real-time evolution, and observable
    /// calculations.
    ///
    /// Returns an error if GPU setup fails. Later calculations using the
    /// interaction return an error if the direction is non-finite or zero.
    ///
    /// # Example
    ///
    /// Set a time-independent dipolar interaction with dipoles aligned along
    /// the $z$-axis.
    ///
    /// ```no_run
    /// # use supergross::{Condensate3D1C, CondensateConfig3D1C};
    /// # fn main() -> Result<(), supergross::SuperGrossError> {
    /// # let mut condensate = Condensate3D1C::new(CondensateConfig3D1C {
    /// #     grid_points_log2: (6, 6, 6),
    /// #     lengths: (16.0, 16.0, 16.0),
    /// #     normalization: 1.0,
    /// #     mass: 1.0,
    /// # })?;
    /// let g_dd = 1.0;
    /// condensate.set_interaction_dipolar(move |_t| g_dd, |_t| (0.0, 0.0, 1.0))?;
    /// # Ok(())
    /// # }
    /// ```
    pub fn set_interaction_dipolar<F, G>(
        &mut self,
        strength: F,
        direction: G,
    ) -> Result<()>
    where
        F: Fn(f64) -> f64 + Send + Sync + 'static,
        G: Fn(f64) -> (f64, f64, f64) + Send + Sync + 'static,
    {
        #[cfg(feature = "cuda")]
        self.gpu.kernels.ensure_dipolar(&self.gpu.state.context)?;

        self.workspace.ensure_cpu2();
        let grid = &self.grid;
        self.dipolar_interaction = Some(DipolarInteraction3D1C {
            strength: Arc::new(strength),
            direction: Arc::new(direction),
            cutoff_radius: 0.5
                * grid.x.length.min(grid.y.length).min(grid.z.length),
        });

        #[cfg(feature = "cuda")]
        self.gpu.kernels.invalidate_potential_kernels();

        Ok(())
    }

    /// Removes the dipolar interaction set with
    /// [`set_interaction_dipolar()`](#method.set_interaction_dipolar).
    pub fn clear_interaction_dipolar(&mut self) {
        self.dipolar_interaction = None;
        self.workspace.clear_cpu2();
        #[cfg(feature = "cuda")]
        self.gpu.kernels.invalidate_potential_kernels();
    }
}
