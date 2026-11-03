use ndarray::Array3;

use super::SystemDipolar;
use crate::error::Result;
use crate::grid::Grid3D;
use crate::system::System3D1C;
use crate::validation::nonzero_finite_vector3;

#[derive(Debug, Clone, Copy)]
pub struct DipolarConfig3D1C {
    pub strength: f64,
    pub direction: (f64, f64, f64),
}

#[allow(dead_code)]
pub struct DipolarState3D1C {
    pub(crate) direction: (f64, f64, f64),
    pub(crate) cutoff_radius: f64,
    pub(crate) workspace: Array3<f64>,
}

impl SystemDipolar for System3D1C {
    fn new_dipolar_state(
        config: &DipolarConfig3D1C,
        grid: &Grid3D,
    ) -> Result<DipolarState3D1C> {
        DipolarState3D1C::new(config, grid)
    }
}

impl DipolarState3D1C {
    pub(crate) fn new(
        config: &DipolarConfig3D1C,
        grid: &Grid3D,
    ) -> Result<Self> {
        nonzero_finite_vector3("direction", config.direction)?;

        let (x, y, z) = config.direction;
        let norm_inv = 1.0 / (x * x + y * y + z * z).sqrt();

        Ok(Self {
            direction: (norm_inv * x, norm_inv * y, norm_inv * z),
            cutoff_radius: 0.5
                * grid.x.length.min(grid.y.length).min(grid.z.length),
            workspace: Array3::zeros((grid.x.size, grid.y.size, grid.z.size)),
        })
    }
}
