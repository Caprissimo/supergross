use std::sync::Arc;

use cudarc::driver::{CudaSlice, CudaStream};

use crate::error::Result;

use super::super::cpu::axis::Axis;

pub(crate) struct AxisGpu {
    pub(crate) pos: CudaSlice<f64>,
    pub(crate) mom: CudaSlice<f64>,
}

impl AxisGpu {
    pub(crate) fn new(axis: &Axis, stream: &Arc<CudaStream>) -> Result<Self> {
        Ok(Self {
            pos: stream.clone_htod(
                axis.pos.as_slice().expect("position grid is contiguous"),
            )?,
            mom: stream.clone_htod(
                axis.mom.as_slice().expect("momentum grid is contiguous"),
            )?,
        })
    }
}
