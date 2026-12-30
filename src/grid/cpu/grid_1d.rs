use super::axis::Axis;

pub struct Grid1D {
    pub(crate) x: Axis,
    #[cfg(feature = "cuda")]
    pub(crate) grid_size: usize,
    #[cfg(feature = "cuda")]
    pub(crate) grid_size_inv: f64,
}

impl Grid1D {
    pub(crate) fn new(size_x: usize, lx: f64) -> Self {
        Self {
            x: Axis::new(0, size_x, lx),
            #[cfg(feature = "cuda")]
            grid_size: size_x,
            #[cfg(feature = "cuda")]
            grid_size_inv: 1.0 / size_x as f64,
        }
    }
}
