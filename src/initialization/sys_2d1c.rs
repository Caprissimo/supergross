use num_complex::Complex;

#[cfg(feature = "cuda")]
use crate::closure::Closure;
use crate::condensate::Condensate;
use crate::error::Result;
use crate::system::System2D1C;

impl Condensate<System2D1C> {
    /// Replaces the order parameter $\psi(\mathbf{r})$ with values from `init` and
    /// normalizes it to the target `normalization` set at construction.
    ///
    /// The closure takes position $\mathbf{r}=(x,y)$ as a tuple and returns a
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
    /// Initialize with a real Gaussian. The initializer converts the returned
    /// `f64` to a complex value with zero imaginary part.
    ///
    /// ```no_run
    /// use supergross::closure;
    /// # use supergross::{Condensate2D1C, CondensateConfig2D1C};
    /// # fn main() -> Result<(), supergross::SuperGrossError> {
    /// # let mut condensate = Condensate2D1C::new(CondensateConfig2D1C {
    /// #     grid_points_log2: (6, 6),
    /// #     lengths: (16.0, 16.0),
    /// #     normalization: 1.0,
    /// #     mass: 1.0,
    /// # })?;
    /// condensate.initialize_psi(closure!(|(x, y)| {
    ///     (-0.5 * (x * x + y * y)).exp()
    /// }))?;
    /// # Ok(())
    /// # }
    /// ```
    ///
    /// Initialize a single vortex at the origin with an isotropic Gaussian envelope.
    ///
    /// $$
    /// \psi(x,y) \propto \rho e^{i\theta} e^{-\rho^2/2}.
    /// $$
    ///
    /// ```no_run
    /// use num_complex::Complex;
    /// use supergross::closure;
    /// # use supergross::{Condensate2D1C, CondensateConfig2D1C};
    /// # fn main() -> Result<(), supergross::SuperGrossError> {
    /// # let mut condensate = Condensate2D1C::new(CondensateConfig2D1C {
    /// #     grid_points_log2: (6, 6),
    /// #     lengths: (16.0, 16.0),
    /// #     normalization: 1.0,
    /// #     mass: 1.0,
    /// # })?;
    /// condensate.initialize_psi(closure!(|(x, y)| {
    ///     let gaussian = (-0.5 * (x * x + y * y)).exp();
    ///     Complex::new(x * gaussian, y * gaussian)
    /// }))?;
    /// # Ok(())
    /// # }
    /// ```
    pub fn initialize_psi<F, R>(
        &mut self,
        #[cfg(feature = "cuda")] init: Closure<F>,
        #[cfg(not(feature = "cuda"))] init: F,
    ) -> Result<()>
    where
        F: Fn((f64, f64)) -> R + Sync,
        R: Into<Complex<f64>>,
    {
        #[cfg(feature = "cuda")]
        let init = {
            if self.use_gpu_for_initialization(false)? {
                return self.initialize_psi_gpu(init);
            }
            init.into_parts().0
        };

        self.initialize_psi_cpu(init)
    }
}
