use ndarray::Array1;
use ndrustfft::FftHandler;

use super::helpers::{momentum_grid, position_grid};

pub(crate) struct Axis {
    pub(crate) size: usize,
    #[cfg(feature = "cuda")]
    pub(crate) size_pow: u32,
    pub(crate) length: f64,
    pub(crate) spacing: f64,
    pub(crate) pos: Array1<f64>,
    pub(crate) mom: Array1<f64>,
    pub(crate) fft: FftHandler<f64>,
}

impl Axis {
    pub(crate) fn new(size: usize, length: f64) -> Self {
        Self {
            size,
            #[cfg(feature = "cuda")]
            size_pow: size.trailing_zeros(),
            length,
            spacing: length / size as f64,
            pos: position_grid(size, length),
            mom: momentum_grid(size, length),
            fft: FftHandler::<f64>::new(size),
        }
    }
}
