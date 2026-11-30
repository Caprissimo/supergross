#[cfg(feature = "cuda")]
use std::sync::Arc;

#[cfg(feature = "cuda")]
use cudarc::cufft::sys::double2;
#[cfg(feature = "cuda")]
use cudarc::driver::{CudaSlice, CudaStream};
use ndarray::Array3;
use num_complex::Complex;

use crate::error::Result;

pub struct Workspace3D1C {
    pub(crate) cpu1: Array3<Complex<f64>>,
    pub(crate) cpu2: Option<Array3<Complex<f64>>>,

    #[cfg(feature = "cuda")]
    pub(crate) gpu1: CudaSlice<double2>,
    #[cfg(feature = "cuda")]
    pub(crate) gpu2: CudaSlice<double2>,
}

impl Workspace3D1C {
    pub(crate) fn new(
        size_x: usize,
        size_y: usize,
        size_z: usize,
        #[cfg(feature = "cuda")] stream: &Arc<CudaStream>,
    ) -> Result<Self> {
        Ok(Self {
            cpu1: Array3::zeros((size_x, size_y, size_z)),
            cpu2: None,
            #[cfg(feature = "cuda")]
            gpu1: stream.alloc_zeros(size_x * size_y * size_z)?,
            #[cfg(feature = "cuda")]
            gpu2: stream.alloc_zeros(size_x * size_y * size_z)?,
        })
    }

    pub(crate) fn ensure_cpu2(&mut self) {
        if self.cpu2.is_none() {
            self.cpu2 = Some(Array3::zeros(self.cpu1.raw_dim()));
        }
    }

    pub(crate) fn clear_cpu2(&mut self) {
        self.cpu2 = None;
    }
}
