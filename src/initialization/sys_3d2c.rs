use num_complex::Complex;

#[cfg(feature = "cuda")]
use crate::closure::Closure;
use crate::components::ComponentId;
use crate::condensate::Condensate;
use crate::error::Result;
use crate::system::System3D2C;

impl Condensate<System3D2C> {
    /// Replaces the selected component's order parameter $\psi_j(\mathbf{r})$
    /// with values from `init` and normalizes it to that component's target in
    /// `normalization` set at construction. The other component is unchanged.
    ///
    /// The closure takes position $\mathbf{r}=(x,y,z)$ as a tuple and returns a
    /// value convertible to `num_complex::Complex<f64>`. When the `cuda` feature
    /// is enabled, wrap the Rust closure with [`closure!`](crate::closure!). The
    /// initialization backend can be selected with
    /// [`set_initialization_backend()`](#method.set_initialization_backend).
    ///
    /// Returns an error if the sampled order parameter cannot be normalized or
    /// initialization fails.
    pub fn initialize_psi<F, R>(
        &mut self,
        component: ComponentId,
        #[cfg(feature = "cuda")] init: Closure<F>,
        #[cfg(not(feature = "cuda"))] init: F,
    ) -> Result<()>
    where
        F: Fn((f64, f64, f64)) -> R + Sync,
        R: Into<Complex<f64>>,
    {
        #[cfg(feature = "cuda")]
        let init = {
            if self.use_gpu_for_initialization(true)? {
                return self.initialize_psi_gpu(component, init);
            }
            init.into_parts().0
        };

        self.initialize_psi_cpu(component, init)
    }
}
