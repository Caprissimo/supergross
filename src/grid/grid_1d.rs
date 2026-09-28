use ndarray::Array1;
use ndrustfft::FftHandler;

use super::helpers::{momentum_grid, position_grid};

pub struct Grid1D {
    pub(crate) nx: usize,
    pub(crate) lx: f64,
    pub(crate) dx: f64,
    pub(crate) x: Array1<f64>,
    pub(crate) px: Array1<f64>,
    pub(crate) fftx: FftHandler<f64>,
}

impl Grid1D {
    pub(crate) fn new(nx: usize, lx: f64) -> Self {
        let dx = lx / nx as f64;
        let x = position_grid(nx, lx);
        let px = momentum_grid(nx, lx);
        let fftx = FftHandler::<f64>::new(nx);

        Self {
            nx,
            lx,
            dx,
            x,
            px,
            fftx,
        }
    }
}
