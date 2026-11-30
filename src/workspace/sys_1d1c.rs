#[cfg(feature = "cuda")]
use std::sync::Arc;

#[cfg(feature = "cuda")]
use cudarc::cufft::sys::double2;
#[cfg(feature = "cuda")]
use cudarc::driver::{CudaSlice, CudaStream};
use ndarray::Array1;
use num_complex::Complex;

use crate::error::Result;

pub struct Workspace1D1C {
    pub(crate) cpu1: Array1<Complex<f64>>,

    #[cfg(feature = "cuda")]
    pub(crate) gpu1: CudaSlice<double2>,
}

impl Workspace1D1C {
    pub(crate) fn new(
        size_x: usize,
        #[cfg(feature = "cuda")] stream: &Arc<CudaStream>,
    ) -> Result<Self> {
        Ok(Self {
            cpu1: Array1::zeros(size_x),
            #[cfg(feature = "cuda")]
            gpu1: stream.alloc_zeros(size_x)?,
        })
    }
}
