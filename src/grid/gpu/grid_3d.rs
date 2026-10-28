use std::sync::Arc;

use cudarc::cufft::{CudaFft, sys::cufftType};
use cudarc::driver::CudaStream;

use crate::error::Result;
use crate::validation::checked_i32;

use super::super::cpu::Grid3D;
use super::axis::AxisGpu;

pub struct Grid3DGpu {
    pub(crate) x: AxisGpu,
    pub(crate) y: AxisGpu,
    pub(crate) z: AxisGpu,
    pub(crate) fft: CudaFft,
}

impl Grid3DGpu {
    pub(crate) fn new(grid: &Grid3D, stream: &Arc<CudaStream>) -> Result<Self> {
        let size_x = checked_i32("size_x_pow", grid.x.size)?;
        let size_y = checked_i32("size_y_pow", grid.y.size)?;
        let size_z = checked_i32("size_z_pow", grid.z.size)?;
        Ok(Self {
            x: AxisGpu::new(&grid.x, stream)?,
            y: AxisGpu::new(&grid.y, stream)?,
            z: AxisGpu::new(&grid.z, stream)?,
            fft: CudaFft::plan_3d(
                size_x,
                size_y,
                size_z,
                cufftType::CUFFT_Z2Z,
                stream.clone(),
            )?,
        })
    }
}
