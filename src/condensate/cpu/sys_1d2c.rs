use std::sync::Arc;

use ndarray::Zip;
use num_complex::Complex;

use crate::components::TwoComponents;
use crate::condensate::Condensate;
#[cfg(feature = "cuda")]
use crate::condensate::gpu::SystemGpu;
use crate::error::Result;
use crate::grid::Grid1D;
use crate::numerics::normalize_component_cpu;
use crate::system::{Interaction2C, System1D2C, Trap1D};
use crate::validation::{axis_point_count, grid_point_count, positive_finite};
use crate::workspace::Workspace1D2C;

/// Parameters used to construct a [`Condensate1D2C`](crate::Condensate1D2C).
pub struct CondensateConfig1D2C {
    /// Base-2 logarithm of the number of grid points. Must be positive and
    /// small enough that the grid size fits on this platform.
    pub grid_points_log2: u32,
    /// Length of the periodic domain $[-L/2, L/2)$. Must be finite and positive.
    pub length: f64,
    /// Target values of $\int dx\\,|\psi_j(x)|^2$ for the first and second
    /// components, respectively. Both must be finite and positive.
    pub normalization: (f64, f64),
    /// Masses $(m_1,m_2)$ in units where $\hbar = 1$. Both must be finite and positive.
    pub mass: (f64, f64),
}

impl Condensate<System1D2C> {
    pub(crate) fn normalize_cpu(&mut self) -> Result<()> {
        normalize_component_cpu(
            &mut self.comps.c1.psi,
            self.grid.x.spacing,
            self.comps.c1.normalization,
        )?;
        normalize_component_cpu(
            &mut self.comps.c2.psi,
            self.grid.x.spacing,
            self.comps.c2.normalization,
        )?;

        Ok(())
    }

    /// Constructs a one-dimensional, two-component condensate on a Cartesian grid.
    ///
    /// Each initial order parameter is a normalized Gaussian with oscillator length
    /// one-tenth of the domain length. Real and imaginary time start at zero.
    /// Use [`initialize_psi()`](#method.initialize_psi) to set different initial
    /// order parameters.
    ///
    /// Returns an error if a configuration value is invalid or initialization
    /// fails.
    ///
    /// # Example
    ///
    /// Initialize a condensate with 64 grid points.
    ///
    /// ```no_run
    /// use supergross::{Condensate1D2C, CondensateConfig1D2C};
    /// # fn main() -> Result<(), supergross::SuperGrossError> {
    /// let condensate = Condensate1D2C::new(CondensateConfig1D2C {
    ///     grid_points_log2: 6,
    ///     length: 16.0,
    ///     normalization: (1.0, 1.0),
    ///     mass: (1.0, 1.0),
    /// })?;
    /// # Ok(())
    /// # }
    /// ```
    pub fn new(config: CondensateConfig1D2C) -> Result<Self> {
        let size_x = axis_point_count("size_x_pow", config.grid_points_log2)?;
        grid_point_count(&[size_x])?;
        positive_finite("lx", config.length)?;
        let (normalization1, normalization2) = config.normalization;
        positive_finite("normalization1", normalization1)?;
        positive_finite("normalization2", normalization2)?;
        let (mass1, mass2) = config.mass;
        positive_finite("mass1", mass1)?;
        positive_finite("mass2", mass2)?;
        let grid = Grid1D::new(size_x, config.length);

        let v_ext1: Trap1D = Arc::new(|_, _| 0.0);
        let v_ext2: Trap1D = Arc::new(|_, _| 0.0);
        let v_int1: Interaction2C = Arc::new(|_, _| 0.0);
        let v_int2: Interaction2C = Arc::new(|_, _| 0.0);
        let e_int: Interaction2C = Arc::new(|_, _| 0.0);

        let x0 = 0.1 * grid.x.length;
        let mut psi1 = Zip::from(&grid.x.pos).par_map_collect(|&x| {
            Complex::new((-0.5 * (x / x0).powi(2)).exp(), 0.0)
        });
        normalize_component_cpu(&mut psi1, grid.x.spacing, normalization1)?;

        let x0 = 0.1 * grid.x.length;
        let mut psi2 = Zip::from(&grid.x.pos).par_map_collect(|&x| {
            Complex::new((-0.5 * (x / x0).powi(2)).exp(), 0.0)
        });
        normalize_component_cpu(&mut psi2, grid.x.spacing, normalization2)?;

        let comps = TwoComponents::new(
            (psi1, psi2),
            (normalization1, normalization2),
            #[cfg(feature = "cuda")]
            grid.x.spacing,
            (mass1, mass2),
            (v_ext1, v_ext2),
            (v_int1, v_int2),
            e_int,
        );

        #[cfg(feature = "cuda")]
        let gpu = SystemGpu::<System1D2C>::new(&grid, &comps)?;

        let workspace = Workspace1D2C::new(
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
