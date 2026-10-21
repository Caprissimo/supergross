use std::sync::Arc;

use cudarc::driver::CudaStream;

use crate::error::Result;

use super::super::cpu::Grid1D;
use super::axis::AxisGpu;

pub struct Grid1DGpu {
    pub(crate) x: AxisGpu,
}

impl Grid1DGpu {
    pub(crate) fn new(grid: &Grid1D, stream: &Arc<CudaStream>) -> Result<Self> {
        Ok(Self {
            x: AxisGpu::new(&grid.x, stream)?,
        })
    }
}
