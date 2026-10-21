use std::sync::Arc;

use cudarc::cufft::{CudaFft, sys::cufftType};
use cudarc::driver::{CudaSlice, CudaStream};

use crate::error::Result;
use crate::validation::checked_i32;

use super::super::cpu::axis::Axis;

pub(crate) struct AxisGpu {
    pub(crate) n: usize,
    pub(crate) spacing: f64,
    pub(crate) pos: CudaSlice<f64>,
    pub(crate) mom: CudaSlice<f64>,
    pub(crate) fft: CudaFft,
}

impl AxisGpu {
    pub(crate) fn new(axis: &Axis, stream: &Arc<CudaStream>) -> Result<Self> {
        let n = checked_i32("nx_pow", axis.n)?;
        Ok(Self {
            n: axis.n,
            spacing: axis.spacing,
            pos: stream.clone_htod(
                axis.pos.as_slice().expect("position grid is contiguous"),
            )?,
            mom: stream.clone_htod(
                axis.mom.as_slice().expect("momentum grid is contiguous"),
            )?,
            fft: CudaFft::plan_1d(n, cufftType::CUFFT_Z2Z, 1, stream.clone())?,
        })
    }
}
