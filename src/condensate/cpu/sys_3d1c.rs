use std::sync::Arc;

use ndarray::{Array3, ArrayView3, Zip};
use num_complex::Complex;

use crate::components::OneComponent;
use crate::condensate::Condensate;
#[cfg(feature = "cuda")]
use crate::condensate::gpu::SystemGpu;
use crate::error::Result;
use crate::grid::Grid3D;
use crate::numerics::normalize_component;
use crate::system::{Interaction1C, System3D1C, Trap3D};
use crate::validation::{axis_point_count, positive_finite};

impl Condensate<System3D1C> {
    pub fn new(
        shape_pow: (u32, u32, u32),
        l: (f64, f64, f64),
        normalization: f64,
        mass: f64,
    ) -> Result<Self> {
        let (size_x_pow, size_y_pow, size_z_pow) = shape_pow;
        let size_x = axis_point_count("size_x_pow", size_x_pow)?;
        let size_y = axis_point_count("size_y_pow", size_y_pow)?;
        let size_z = axis_point_count("size_z_pow", size_z_pow)?;
        let (lx, ly, lz) = l;
        positive_finite("lx", lx)?;
        positive_finite("ly", ly)?;
        positive_finite("lz", lz)?;
        positive_finite("normalization", normalization)?;
        positive_finite("mass", mass)?;
        let grid = Grid3D::new((size_x, size_y, size_z), l);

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
        normalize_component(&mut psi, grid.dxdydz, normalization)?;

        let comps = OneComponent::new(
            psi,
            normalization,
            #[cfg(feature = "cuda")]
            grid.dxdydz,
            mass,
            v_ext,
            v_int,
            e_int,
            Array3::<Complex<f64>>::zeros((size_x, size_y, size_z)),
        );

        #[cfg(feature = "cuda")]
        let gpu = SystemGpu::<System3D1C>::new(&grid, &comps)?;

        Ok(Self {
            grid,
            comps,
            #[cfg(feature = "cuda")]
            gpu,
            #[cfg(feature = "cuda")]
            initialization_backend: Default::default(),
            #[cfg(feature = "cuda")]
            observables_backend: Default::default(),
            ground_state_method: None,
            imaginary_time: 0.0,
            real_time: 0.0,
        })
    }

    #[cfg(not(feature = "cuda"))]
    pub fn set_trap<F>(&mut self, trap: F)
    where
        F: Fn((f64, f64, f64), f64) -> f64 + Send + Sync + 'static,
    {
        self.comps.c1.v_ext = Arc::new(trap);
    }

    #[cfg(not(feature = "cuda"))]
    pub fn set_interaction_potential<F>(&mut self, interaction_potential: F)
    where
        F: Fn(f64, f64) -> f64 + Send + Sync + 'static,
    {
        self.comps.c1.v_int = Arc::new(interaction_potential);
    }

    #[cfg(not(feature = "cuda"))]
    pub fn set_interaction_energy_density<F>(
        &mut self,
        interaction_energy_density: F,
    ) where
        F: Fn(f64, f64) -> f64 + Send + Sync + 'static,
    {
        self.comps.e_int = Arc::new(interaction_energy_density);
    }

    pub fn order_parameter(&mut self) -> Result<ArrayView3<'_, Complex<f64>>> {
        #[cfg(feature = "cuda")]
        self.sync_cpu()?;

        Ok(self.comps.c1.psi.view())
    }

    pub fn order_parameter_owned(&mut self) -> Result<Array3<Complex<f64>>> {
        Ok(self.order_parameter()?.to_owned())
    }
}
