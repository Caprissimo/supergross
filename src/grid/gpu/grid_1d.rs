use std::sync::Arc;

use cudarc::cufft::{CudaFft, sys::cufftType};
use cudarc::driver::CudaStream;

use crate::error::Result;
use crate::validation::checked_i32;

use super::super::cpu::Grid1D;
use super::axis::AxisGpu;

pub struct Grid1DGpu {
    pub(crate) x: AxisGpu,
    pub(crate) fft: CudaFft,
}

impl Grid1DGpu {
    pub(crate) fn new(grid: &Grid1D, stream: &Arc<CudaStream>) -> Result<Self> {
        let size_x = checked_i32("size_x_pow", grid.x.size)?;
        Ok(Self {
            x: AxisGpu::new(&grid.x, stream)?,
            fft: CudaFft::plan_1d(
                size_x,
                cufftType::CUFFT_Z2Z,
                1,
                stream.clone(),
            )?,
        })
    }
}
