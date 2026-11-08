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
    pub(crate) fft: CudaFft,
    pub(crate) fft_x: CudaFft,
    pub(crate) fft_y: CudaFft,
}

impl Grid2DGpu {
    pub(crate) fn new(grid: &Grid2D, stream: &Arc<CudaStream>) -> Result<Self> {
        let size_x = checked_i32("size_x_pow", grid.x.size)?;
        let size_y = checked_i32("size_y_pow", grid.y.size)?;
        Ok(Self {
            x: AxisGpu::new(&grid.x, stream)?,
            y: AxisGpu::new(&grid.y, stream)?,
            fft: CudaFft::plan_2d(
                size_x,
                size_y,
                cufftType::CUFFT_Z2Z,
                stream.clone(),
            )?,
            fft_x: CudaFft::plan_many(
                &[size_x],
                Some(&[size_x]),
                size_y,
                1,
                Some(&[size_x]),
                size_y,
                1,
                cufftType::CUFFT_Z2Z,
                size_y,
                stream.clone(),
            )?,
            fft_y: CudaFft::plan_1d(
                size_y,
                cufftType::CUFFT_Z2Z,
                size_x,
                stream.clone(),
            )?,
        })
    }
}
