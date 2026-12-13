use num_complex::Complex;

use super::validate_gaussian_modes;
#[cfg(feature = "cuda")]
use crate::closure::Closure;
use crate::components::ComponentId;
use crate::condensate::Condensate;
use crate::error::Result;
use crate::system::System1D2C;

impl Condensate<System1D2C> {
    /// Replaces the selected component's order parameter $\psi_j(x)$ with values
    /// from `init` and normalizes it to that component's target in
    /// `normalization` set at construction. The other component is unchanged.
    ///
    /// The closure takes position $x$ and returns a value convertible to
    /// `num_complex::Complex<f64>`. When the `cuda` feature is enabled, wrap the
    /// Rust closure with [`closure!`](crate::closure!). The initialization backend
    /// can be selected with
    /// [`set_initialization_backend()`](#method.set_initialization_backend).
    ///
    /// Returns an error if the sampled order parameter cannot be normalized or
    /// initialization fails. On error, reinitialize the selected component
    /// before using it again.
    ///
    /// # Examples
    ///
    /// Initialize the first component with a real Gaussian. The initializer
    /// converts the returned `f64` to a complex value with zero imaginary part.
    ///
    /// ```no_run
    /// use supergross::{ComponentId, closure};
    /// # use supergross::{Condensate1D2C, CondensateConfig1D2C};
    /// # fn main() -> Result<(), supergross::SuperGrossError> {
    /// # let mut condensate = Condensate1D2C::new(CondensateConfig1D2C {
    /// #     grid_points_log2: 6,
    /// #     length: 16.0,
    /// #     normalization: (1.0, 1.0),
    /// #     mass: (1.0, 1.0),
    /// # })?;
    /// condensate.initialize_psi(
    ///     ComponentId::First,
    ///     closure!(|x| {
    ///         (-0.5 * x * x).exp()
    ///     }),
    /// )?;
    /// # Ok(())
    /// # }
    /// ```
    ///
    /// Initialize a Gaussian wave packet with a linear phase and wave number $k$.
    ///
    /// $$
    /// \psi(x) \propto e^{-x^2/2} e^{ikx}.
    /// $$
    ///
    /// ```no_run
    /// use num_complex::Complex;
    /// use supergross::{ComponentId, closure};
    /// # use supergross::{Condensate1D2C, CondensateConfig1D2C};
    /// # fn main() -> Result<(), supergross::SuperGrossError> {
    /// # let mut condensate = Condensate1D2C::new(CondensateConfig1D2C {
    /// #     grid_points_log2: 6,
    /// #     length: 16.0,
    /// #     normalization: (1.0, 1.0),
    /// #     mass: (1.0, 1.0),
    /// # })?;
    /// condensate.initialize_psi(
    ///     ComponentId::First,
    ///     closure!(|x| {
    ///         let k = 1.0;
    ///         let gaussian = (-0.5 * x * x).exp();
    ///         let phase = k * x;
    ///         Complex::new(gaussian * phase.cos(), gaussian * phase.sin())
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
        F: Fn(f64) -> R + Sync,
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

    /// Replaces the selected component's order parameter with
    ///
    /// $$
    /// \psi_j(x) \propto e^{-\omega x^2/2}
    /// \sum_{n=0}^{m-1} c_n e^{2\pi i n x/L}.
    /// $$
    ///
    /// Here $L$ is the domain length, $m$ is the number of coefficients, and
    /// $c_n$ is `coefficients[n]`. The order parameter is normalized to the
    /// selected component's target in `normalization` set at construction.
    /// The other component is unchanged.
    /// Use [`set_initialization_backend()`](#method.set_initialization_backend)
    /// to select the initialization backend.
    ///
    /// Returns an error if `omega` is nonfinite or nonpositive, if any
    /// coefficient is nonfinite, or if there is no nonzero coefficient.
    /// If initialization or normalization fails after validation, reinitialize
    /// the selected component before using it again.
    ///
    /// # Example
    ///
    /// Initialize the first component with equal coefficients for modes
    /// $n = 0$ and $n = 1$.
    ///
    /// ```no_run
    /// use supergross::ComponentId;
    /// # use supergross::{Condensate1D2C, CondensateConfig1D2C};
    /// # fn main() -> Result<(), supergross::SuperGrossError> {
    /// # let mut condensate = Condensate1D2C::new(CondensateConfig1D2C {
    /// #     grid_points_log2: 6,
    /// #     length: 16.0,
    /// #     normalization: (1.0, 1.0),
    /// #     mass: (1.0, 1.0),
    /// # })?;
    /// condensate.initialize_psi_gaussian_modes(ComponentId::First, 1.0, &[1.0, 1.0])?;
    /// # Ok(())
    /// # }
    /// ```
    pub fn initialize_psi_gaussian_modes(
        &mut self,
        component: ComponentId,
        omega: f64,
        coefficients: &[f64],
    ) -> Result<()> {
        validate_gaussian_modes(&[("omega", omega)], coefficients)?;

        #[cfg(feature = "cuda")]
        if self.use_gpu_for_initialization(true)? {
            return self.initialize_psi_gaussian_modes_gpu(
                component,
                omega,
                coefficients,
            );
        }

        self.initialize_psi_gaussian_modes_cpu(component, omega, coefficients)
    }
}
