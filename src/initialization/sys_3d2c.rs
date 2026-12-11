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
    ///
    /// # Examples
    ///
    /// Initialize the first component with a real Gaussian. The initializer
    /// converts the returned `f64` to a complex value with zero imaginary part.
    ///
    /// ```no_run
    /// use supergross::{ComponentId, closure};
    /// # use supergross::{Condensate3D2C, CondensateConfig3D2C};
    /// # fn main() -> Result<(), supergross::SuperGrossError> {
    /// # let mut condensate = Condensate3D2C::new(CondensateConfig3D2C {
    /// #     grid_points_log2: (6, 6, 6),
    /// #     lengths: (16.0, 16.0, 16.0),
    /// #     normalization: (1.0, 1.0),
    /// #     mass: (1.0, 1.0),
    /// # })?;
    /// condensate.initialize_psi(
    ///     ComponentId::First,
    ///     closure!(|(x, y, z)| {
    ///         (-0.5 * (x * x + y * y + z * z)).exp()
    ///     }),
    /// )?;
    /// # Ok(())
    /// # }
    /// ```
    ///
    /// Initialize a single vortex along the $z$-axis with an isotropic Gaussian envelope.
    ///
    /// $$
    /// \psi(x,y,z) \propto \rho e^{i\theta} e^{-(\rho^2+z^2)/2}.
    /// $$
    ///
    /// ```no_run
    /// use num_complex::Complex;
    /// use supergross::{ComponentId, closure};
    /// # use supergross::{Condensate3D2C, CondensateConfig3D2C};
    /// # fn main() -> Result<(), supergross::SuperGrossError> {
    /// # let mut condensate = Condensate3D2C::new(CondensateConfig3D2C {
    /// #     grid_points_log2: (6, 6, 6),
    /// #     lengths: (16.0, 16.0, 16.0),
    /// #     normalization: (1.0, 1.0),
    /// #     mass: (1.0, 1.0),
    /// # })?;
    /// condensate.initialize_psi(
    ///     ComponentId::First,
    ///     closure!(|(x, y, z)| {
    ///         let gaussian = (-0.5 * (x * x + y * y + z * z)).exp();
    ///         Complex::new(x * gaussian, y * gaussian)
    ///     }),
    /// )?;
    /// # Ok(())
    /// # }
    /// ```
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
