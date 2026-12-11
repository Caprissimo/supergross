use std::sync::Arc;

use ndarray::Zip;
use num_complex::Complex;

use crate::components::OneComponent;
use crate::condensate::Condensate;
#[cfg(feature = "cuda")]
use crate::condensate::gpu::SystemGpu;
use crate::error::Result;
use crate::grid::Grid1D;
use crate::numerics::normalize_component_cpu;
use crate::system::{Interaction1C, System1D1C, Trap1D};
use crate::validation::{axis_point_count, grid_point_count, positive_finite};
use crate::workspace::Workspace1D1C;

/// Parameters used to construct a [`Condensate1D1C`](crate::Condensate1D1C).
pub struct CondensateConfig1D1C {
    /// Base-2 logarithm of the number of grid points. Must be positive and
    /// small enough that the grid size fits on this platform.
    pub grid_points_log2: u32,
    /// Length of the periodic domain $[-L/2, L/2)$. Must be finite and positive.
    pub length: f64,
    /// Target value of $\int dx\\,|\psi(x)|^2$. Must be finite and positive.
    pub normalization: f64,
    /// Mass $m$ in units where $\hbar = 1$. Must be finite and positive.
    pub mass: f64,
}

impl Condensate<System1D1C> {
    pub(crate) fn normalize_cpu(&mut self) -> Result<()> {
        normalize_component_cpu(
            &mut self.comps.c1.psi,
            self.grid.x.spacing,
            self.comps.c1.normalization,
        )?;

        Ok(())
    }

    /// Constructs a one-dimensional, single-component condensate on a Cartesian grid.
    ///
    /// The initial order parameter is a normalized Gaussian with oscillator length
    /// one-tenth of the domain length. Real and imaginary time start at zero.
    /// Use [`initialize_psi()`](#method.initialize_psi) to set a different initial
    /// order parameter.
    ///
    /// Returns an error if a configuration value is invalid or initialization
    /// fails.
    ///
    /// # Example
    ///
    /// Initialize a condensate with 64 grid points.
    ///
    /// ```no_run
    /// use supergross::{Condensate1D1C, CondensateConfig1D1C};
    /// # fn main() -> Result<(), supergross::SuperGrossError> {
    /// let condensate = Condensate1D1C::new(CondensateConfig1D1C {
    ///     grid_points_log2: 6,
    ///     length: 16.0,
    ///     normalization: 1.0,
    ///     mass: 1.0,
    /// })?;
    /// # Ok(())
    /// # }
    /// ```
    pub fn new(config: CondensateConfig1D1C) -> Result<Self> {
        let size_x = axis_point_count("size_x_pow", config.grid_points_log2)?;
        grid_point_count(&[size_x])?;
        positive_finite("lx", config.length)?;
        positive_finite("normalization", config.normalization)?;
        positive_finite("mass", config.mass)?;
        let grid = Grid1D::new(size_x, config.length);

        let v_ext: Trap1D = Arc::new(|_, _| 0.0);
        let v_int: Interaction1C = Arc::new(|_, _| 0.0);
        let e_int: Interaction1C = Arc::new(|_, _| 0.0);

        let x0 = 0.1 * grid.x.length;
        let mut psi = Zip::from(&grid.x.pos).par_map_collect(|&x| {
            Complex::new((-0.5 * (x / x0).powi(2)).exp(), 0.0)
        });
        normalize_component_cpu(
            &mut psi,
            grid.x.spacing,
            config.normalization,
        )?;

        let comps = OneComponent::new(
            psi,
            config.normalization,
            #[cfg(feature = "cuda")]
            grid.x.spacing,
            config.mass,
            v_ext,
            v_int,
            e_int,
        );

        #[cfg(feature = "cuda")]
        let gpu = SystemGpu::<System1D1C>::new(&grid, &comps)?;

        let workspace = Workspace1D1C::new(
            size_x,
            #[cfg(feature = "cuda")]
            &gpu.state.stream,
        )?;

        Ok(Self {
            grid,
            comps,
            workspace,
            frame: None,
            dipolar_interaction: None,
            ground_state_constraint: None,
            imaginary_time: 0.0,
            real_time: 0.0,
            slice: None,
            ground_state_method: None,
            evolve_method: None,
            ground_state_monitor: None,
            evolve_monitor: None,
            #[cfg(feature = "cuda")]
            gpu,
            #[cfg(feature = "cuda")]
            initialization_backend: Default::default(),
            #[cfg(feature = "cuda")]
            observables_backend: Default::default(),
        })
    }
}
