use super::axis::Axis;

pub struct Grid1D {
    pub(crate) x: Axis,
    #[cfg(feature = "cuda")]
    pub(crate) n: usize,
    #[cfg(feature = "cuda")]
    pub(crate) n_inv: f64,
}

impl Grid1D {
    pub(crate) fn new(nx: usize, lx: f64) -> Self {
        Self {
            x: Axis::new(nx, lx),
            #[cfg(feature = "cuda")]
            n: nx,
            #[cfg(feature = "cuda")]
            n_inv: 1.0 / nx as f64,
        }
    }
}
