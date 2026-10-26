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
        let nx = checked_i32("nx_pow", grid.x.n)?;
        let ny = checked_i32("ny_pow", grid.y.n)?;
        let nz = checked_i32("nz_pow", grid.z.n)?;
        Ok(Self {
            x: AxisGpu::new(&grid.x, stream)?,
            y: AxisGpu::new(&grid.y, stream)?,
            z: AxisGpu::new(&grid.z, stream)?,
            fft: CudaFft::plan_3d(
                nx,
                ny,
                nz,
                cufftType::CUFFT_Z2Z,
                stream.clone(),
            )?,
        })
    }
}
