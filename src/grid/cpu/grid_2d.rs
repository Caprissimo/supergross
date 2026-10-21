use super::axis::Axis;

pub struct Grid2D {
    pub(crate) x: Axis,
    pub(crate) y: Axis,
    pub(crate) dxdy: f64,
}

impl Grid2D {
    pub(crate) fn new(n: (usize, usize), l: (f64, f64)) -> Self {
        let (nx, ny) = n;
        let (lx, ly) = l;
        let dxdy = (lx / nx as f64) * (ly / ny as f64);

        Self {
            x: Axis::new(nx, lx),
            y: Axis::new(ny, ly),
            dxdy,
        }
    }
}
