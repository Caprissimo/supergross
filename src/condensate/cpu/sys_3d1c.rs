use std::sync::Arc;

use ndarray::Zip;
use num_complex::Complex;

use crate::components::OneComponent;
use crate::condensate::Condensate;
#[cfg(feature = "cuda")]
use crate::condensate::gpu::SystemGpu;
use crate::error::Result;
use crate::grid::Grid3D;
use crate::numerics::normalize_component_cpu;
use crate::system::{Interaction1C, System3D1C, Trap3D};
use crate::validation::{axis_point_count, grid_point_count, positive_finite};
use crate::workspace::Workspace3D1C;

/// Parameters used to construct a [`Condensate3D1C`](crate::Condensate3D1C).
pub struct CondensateConfig3D1C {
    /// Base-2 logarithms of the grid point counts in the $x$, $y$, and $z$ directions.
    /// All must be positive and small enough that the grid sizes fit on this platform.
    pub grid_points_log2: (u32, u32, u32),
    /// Lengths $(L_x,L_y,L_z)$ of the periodic domains in $x$, $y$, and $z$,
    /// each spanning $[-L_i/2,L_i/2)$ along its axis. All must be finite and positive.
    pub lengths: (f64, f64, f64),
    /// Target value of $\int d\mathbf{r}\\,|\psi(\mathbf{r})|^2$. Must be finite and positive.
    pub normalization: f64,
    /// Mass $m$ in units where $\hbar = 1$. Must be finite and positive.
    pub mass: f64,
}

impl Condensate<System3D1C> {
    pub(crate) fn normalize_cpu(&mut self) -> Result<()> {
        normalize_component_cpu(
            &mut self.comps.c1.psi,
            self.grid.dxdydz,
            self.comps.c1.normalization,
        )?;

        Ok(())
    }

    /// Constructs a three-dimensional, single-component condensate on a Cartesian grid.
    ///
    /// The initial order parameter is a normalized Gaussian with oscillator lengths
    /// one-tenth of the respective domain lengths. Real and imaginary time start at
    /// zero. Use [`initialize_psi()`](#method.initialize_psi) to set a different
    /// initial order parameter.
    ///
    /// Returns an error if a configuration value is invalid or initialization
    /// fails.
    ///
    /// # Example
    ///
    /// Initialize a condensate with 64 grid points along each axis.
    ///
    /// ```no_run
    /// use supergross::{Condensate3D1C, CondensateConfig3D1C};
    /// # fn main() -> Result<(), supergross::SuperGrossError> {
    /// let condensate = Condensate3D1C::new(CondensateConfig3D1C {
    ///     grid_points_log2: (6, 6, 6),
    ///     lengths: (16.0, 16.0, 16.0),
    ///     normalization: 1.0,
    ///     mass: 1.0,
    /// })?;
    /// # Ok(())
    /// # }
    /// ```
    pub fn new(config: CondensateConfig3D1C) -> Result<Self> {
        let (size_x_pow, size_y_pow, size_z_pow) = config.grid_points_log2;
        let size_x = axis_point_count("size_x_pow", size_x_pow)?;
        let size_y = axis_point_count("size_y_pow", size_y_pow)?;
        let size_z = axis_point_count("size_z_pow", size_z_pow)?;
        grid_point_count(&[size_x, size_y, size_z])?;
        let (lx, ly, lz) = config.lengths;
        positive_finite("lx", lx)?;
        positive_finite("ly", ly)?;
        positive_finite("lz", lz)?;
        positive_finite("normalization", config.normalization)?;
        positive_finite("mass", config.mass)?;
        let grid = Grid3D::new((size_x, size_y, size_z), config.lengths);

        let v_ext: Trap3D = Arc::new(|(_, _, _), _| 0.0);
        let v_int: Interaction1C = Arc::new(|_, _| 0.0);
        let e_int: Interaction1C = Arc::new(|_, _| 0.0);

        let x0 = 0.1 * grid.x.length;
        let y0 = 0.1 * grid.y.length;
        let z0 = 0.1 * grid.z.length;
        let mut psi = Zip::from(ndarray::indices((
            grid.x.size,
            grid.y.size,
            grid.z.size,
        )))
        .par_map_collect(|(i, j, k)| {
            let x = grid.x.pos[i];
            let y = grid.y.pos[j];
            let z = grid.z.pos[k];
            let exponent =
                -0.5 * ((x / x0).powi(2) + (y / y0).powi(2) + (z / z0).powi(2));
            Complex::new(exponent.exp(), 0.0)
        });
        normalize_component_cpu(&mut psi, grid.dxdydz, config.normalization)?;

        let comps = OneComponent::new(
            psi,
            config.normalization,
            #[cfg(feature = "cuda")]
            grid.dxdydz,
            config.mass,
            v_ext,
            v_int,
            e_int,
        );

        #[cfg(feature = "cuda")]
        let gpu = SystemGpu::<System3D1C>::new(&grid, &comps)?;

        let workspace = Workspace3D1C::new(
            size_x,
            size_y,
            size_z,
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
