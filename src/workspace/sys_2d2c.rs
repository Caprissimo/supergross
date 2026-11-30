#[cfg(feature = "cuda")]
use std::sync::Arc;

#[cfg(feature = "cuda")]
use cudarc::cufft::sys::double2;
#[cfg(feature = "cuda")]
use cudarc::driver::{CudaSlice, CudaStream};
use ndarray::Array2;
use num_complex::Complex;

use crate::error::Result;

pub struct Workspace2D2C {
    pub(crate) cpu1: Array2<Complex<f64>>,

    #[cfg(feature = "cuda")]
    pub(crate) gpu1: CudaSlice<double2>,
}

impl Workspace2D2C {
    pub(crate) fn new(
        size_x: usize,
        size_y: usize,
        #[cfg(feature = "cuda")] stream: &Arc<CudaStream>,
    ) -> Result<Self> {
        Ok(Self {
            cpu1: Array2::zeros((size_x, size_y)),
            #[cfg(feature = "cuda")]
            gpu1: stream.alloc_zeros(size_x * size_y)?,
        })
    }
}
