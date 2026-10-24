use std::sync::Arc;

use cudarc::cufft::{CudaFft, sys::cufftType};
use cudarc::driver::CudaStream;

use crate::error::Result;
use crate::validation::checked_i32;

use super::super::cpu::Grid2D;
use super::axis::AxisGpu;

pub struct Grid2DGpu {
    pub(crate) x: AxisGpu,
    pub(crate) y: AxisGpu,
    pub(crate) n_inv: f64,
    pub(crate) fft: CudaFft,
}

impl Grid2DGpu {
    pub(crate) fn new(grid: &Grid2D, stream: &Arc<CudaStream>) -> Result<Self> {
        let nx = checked_i32("nx_pow", grid.x.n)?;
        let ny = checked_i32("ny_pow", grid.y.n)?;
        Ok(Self {
            x: AxisGpu::new(&grid.x, stream)?,
            y: AxisGpu::new(&grid.y, stream)?,
            n_inv: 1.0 / (grid.x.n * grid.y.n) as f64,
            fft: CudaFft::plan_2d(
                nx,
                ny,
                cufftType::CUFFT_Z2Z,
                stream.clone(),
            )?,
        })
    }
}
