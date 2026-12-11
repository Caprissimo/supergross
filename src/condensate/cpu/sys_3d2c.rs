use std::sync::Arc;

use ndarray::Zip;
use num_complex::Complex;

use crate::components::TwoComponents;
use crate::condensate::Condensate;
#[cfg(feature = "cuda")]
use crate::condensate::gpu::SystemGpu;
use crate::error::Result;
use crate::grid::Grid3D;
use crate::numerics::normalize_component_cpu;
use crate::system::{Interaction2C, System3D2C, Trap3D};
use crate::validation::{axis_point_count, grid_point_count, positive_finite};
use crate::workspace::Workspace3D2C;

/// Parameters used to construct a [`Condensate3D2C`](crate::Condensate3D2C).
pub struct CondensateConfig3D2C {
    /// Base-2 logarithms of the grid point counts in the $x$, $y$, and $z$ directions.
    /// All must be positive and small enough that the grid sizes fit on this platform.
    pub grid_points_log2: (u32, u32, u32),
    /// Lengths $(L_x,L_y,L_z)$ of the periodic domains in $x$, $y$, and $z$,
    /// each spanning $[-L_i/2,L_i/2)$ along its axis. All must be finite and positive.
    pub lengths: (f64, f64, f64),
    /// Target values of $\int d\mathbf{r}\\,|\psi_j(\mathbf{r})|^2$ for the first
    /// and second components, respectively. Both must be finite and positive.
    pub normalization: (f64, f64),
    /// Masses $(m_1,m_2)$ in units where $\hbar = 1$. Both must be finite and positive.
    pub mass: (f64, f64),
}

impl Condensate<System3D2C> {
    pub(crate) fn normalize_cpu(&mut self) -> Result<()> {
        normalize_component_cpu(
            &mut self.comps.c1.psi,
            self.grid.dxdydz,
            self.comps.c1.normalization,
        )?;
        normalize_component_cpu(
            &mut self.comps.c2.psi,
            self.grid.dxdydz,
            self.comps.c2.normalization,
        )?;

        Ok(())
    }

    /// Constructs a three-dimensional, two-component condensate on a Cartesian grid.
    ///
    /// Each initial order parameter is a normalized Gaussian with oscillator lengths
    /// one-tenth of the respective domain lengths. Real and imaginary time start at
    /// zero. Use [`initialize_psi()`](#method.initialize_psi) to set different
    /// initial order parameters.
    ///
    /// Returns an error if a configuration value is invalid or initialization
    /// fails.
    ///
    /// # Example
    ///
    /// Initialize a condensate with 64 grid points along each axis.
    ///
    /// ```no_run
    /// use supergross::{Condensate3D2C, CondensateConfig3D2C};
    /// # fn main() -> Result<(), supergross::SuperGrossError> {
    /// let condensate = Condensate3D2C::new(CondensateConfig3D2C {
    ///     grid_points_log2: (6, 6, 6),
    ///     lengths: (16.0, 16.0, 16.0),
    ///     normalization: (1.0, 1.0),
    ///     mass: (1.0, 1.0),
    /// })?;
    /// # Ok(())
    /// # }
    /// ```
    pub fn new(config: CondensateConfig3D2C) -> Result<Self> {
        let (size_x_pow, size_y_pow, size_z_pow) = config.grid_points_log2;
        let size_x = axis_point_count("size_x_pow", size_x_pow)?;
        let size_y = axis_point_count("size_y_pow", size_y_pow)?;
        let size_z = axis_point_count("size_z_pow", size_z_pow)?;
        grid_point_count(&[size_x, size_y, size_z])?;
        let (lx, ly, lz) = config.lengths;
        positive_finite("lx", lx)?;
        positive_finite("ly", ly)?;
        positive_finite("lz", lz)?;
        let (normalization1, normalization2) = config.normalization;
        positive_finite("normalization1", normalization1)?;
        positive_finite("normalization2", normalization2)?;
        let (mass1, mass2) = config.mass;
        positive_finite("mass1", mass1)?;
        positive_finite("mass2", mass2)?;
        let grid = Grid3D::new((size_x, size_y, size_z), config.lengths);

        let v_ext1: Trap3D = Arc::new(|(_, _, _), _| 0.0);
        let v_ext2: Trap3D = Arc::new(|(_, _, _), _| 0.0);
        let v_int1: Interaction2C = Arc::new(|_, _| 0.0);
        let v_int2: Interaction2C = Arc::new(|_, _| 0.0);
        let e_int: Interaction2C = Arc::new(|_, _| 0.0);

        let x0 = 0.1 * grid.x.length;
        let y0 = 0.1 * grid.y.length;
        let z0 = 0.1 * grid.z.length;
        let mut psi1 = Zip::from(ndarray::indices((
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
        normalize_component_cpu(&mut psi1, grid.dxdydz, normalization1)?;

        let x0 = 0.1 * grid.x.length;
        let y0 = 0.1 * grid.y.length;
        let z0 = 0.1 * grid.z.length;
        let mut psi2 = Zip::from(ndarray::indices((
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
        normalize_component_cpu(&mut psi2, grid.dxdydz, normalization2)?;

        let comps = TwoComponents::new(
            (psi1, psi2),
            (normalization1, normalization2),
            #[cfg(feature = "cuda")]
            grid.dxdydz,
            (mass1, mass2),
            (v_ext1, v_ext2),
            (v_int1, v_int2),
            e_int,
        );

        #[cfg(feature = "cuda")]
        let gpu = SystemGpu::<System3D2C>::new(&grid, &comps)?;

        let workspace = Workspace3D2C::new(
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
