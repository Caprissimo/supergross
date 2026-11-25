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
    pub(crate) fft_x: CudaFft,
    pub(crate) fft_y: CudaFft,
    pub(crate) fft_z: CudaFft,
}

impl Grid3DGpu {
    pub(crate) fn new(grid: &Grid3D, stream: &Arc<CudaStream>) -> Result<Self> {
        let size_x = checked_i32("size_x_pow", grid.x.size)?;
        let size_y = checked_i32("size_y_pow", grid.y.size)?;
        let size_z = checked_i32("size_z_pow", grid.z.size)?;
        let size_xy = checked_i32("size_xy", grid.x.size * grid.y.size)?;
        let size_yz = checked_i32("size_yz", grid.y.size * grid.z.size)?;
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
            fft_x: CudaFft::plan_many(
                &[size_x],
                Some(&[size_x]),
                size_yz,
                1,
                Some(&[size_x]),
                size_yz,
                1,
                cufftType::CUFFT_Z2Z,
                size_yz,
                stream.clone(),
            )?,
            fft_y: CudaFft::plan_many(
                &[size_y],
                Some(&[size_y]),
                size_z,
                1,
                Some(&[size_y]),
                size_z,
                1,
                cufftType::CUFFT_Z2Z,
                size_z,
                stream.clone(),
            )?,
            fft_z: CudaFft::plan_1d(
                size_z,
                cufftType::CUFFT_Z2Z,
                size_xy,
                stream.clone(),
            )?,
        })
    }
}
