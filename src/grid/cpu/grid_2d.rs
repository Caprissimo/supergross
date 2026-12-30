use super::axis::Axis;

pub struct Grid2D {
    pub(crate) x: Axis,
    pub(crate) y: Axis,
    #[cfg(feature = "cuda")]
    pub(crate) grid_size: usize,
    #[cfg(feature = "cuda")]
    pub(crate) grid_size_inv: f64,
    pub(crate) dxdy: f64,
}

impl Grid2D {
    pub(crate) fn new(shape: (usize, usize), l: (f64, f64)) -> Self {
        let (size_x, size_y) = shape;
        let (lx, ly) = l;
        let dxdy = (lx / size_x as f64) * (ly / size_y as f64);

        Self {
            x: Axis::new(0, size_x, lx),
            y: Axis::new(1, size_y, ly),
            #[cfg(feature = "cuda")]
            grid_size: size_x * size_y,
            #[cfg(feature = "cuda")]
            grid_size_inv: 1.0 / (size_x * size_y) as f64,
            dxdy,
        }
    }
}
