use ndarray::Array1;
use ndrustfft::FftHandler;

use super::helpers::{momentum_grid, position_grid};

pub(crate) struct Axis {
    pub(crate) n: usize,
    #[cfg(feature = "cuda")]
    pub(crate) n_pow: u32,
    pub(crate) length: f64,
    pub(crate) spacing: f64,
    pub(crate) pos: Array1<f64>,
    pub(crate) mom: Array1<f64>,
    pub(crate) fft: FftHandler<f64>,
}

impl Axis {
    pub(crate) fn new(n: usize, length: f64) -> Self {
        Self {
            n,
            #[cfg(feature = "cuda")]
            n_pow: n.trailing_zeros(),
            length,
            spacing: length / n as f64,
            pos: position_grid(n, length),
            mom: momentum_grid(n, length),
            fft: FftHandler::<f64>::new(n),
        }
    }
}
