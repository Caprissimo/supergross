use ndarray::Array1;
use ndrustfft::FftHandler;

use super::helpers::{momentum_grid, position_grid};

pub(crate) struct Axis {
    pub(crate) index: usize,
    pub(crate) size: usize,
    #[cfg(feature = "cuda")]
    pub(crate) size_pow: u32,
    #[cfg(feature = "cuda")]
    pub(crate) size_inv: f64,
    pub(crate) length: f64,
    pub(crate) spacing: f64,
    pub(crate) pos: Array1<f64>,
    pub(crate) mom: Array1<f64>,
    pub(crate) fft: FftHandler<f64>,
}

impl Axis {
    pub(crate) fn new(index: usize, size: usize, length: f64) -> Self {
        Self {
            index,
            size,
            #[cfg(feature = "cuda")]
            size_pow: size.trailing_zeros(),
            #[cfg(feature = "cuda")]
            size_inv: 1.0 / size as f64,
            length,
            spacing: length / size as f64,
            pos: position_grid(size, length),
            mom: momentum_grid(size, length),
            fft: FftHandler::<f64>::new(size),
        }
    }
}
