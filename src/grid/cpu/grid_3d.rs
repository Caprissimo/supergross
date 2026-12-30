use super::axis::Axis;

pub struct Grid3D {
    pub(crate) x: Axis,
    pub(crate) y: Axis,
    pub(crate) z: Axis,
    #[cfg(feature = "cuda")]
    pub(crate) grid_size: usize,
    #[cfg(feature = "cuda")]
    pub(crate) grid_size_inv: f64,
    pub(crate) dxdydz: f64,
}

impl Grid3D {
    pub(crate) fn new(
        shape: (usize, usize, usize),
        l: (f64, f64, f64),
    ) -> Self {
        let (size_x, size_y, size_z) = shape;
        let (lx, ly, lz) = l;
        let dxdydz =
            (lx / size_x as f64) * (ly / size_y as f64) * (lz / size_z as f64);

        Self {
            x: Axis::new(0, size_x, lx),
            y: Axis::new(1, size_y, ly),
            z: Axis::new(2, size_z, lz),
            #[cfg(feature = "cuda")]
            grid_size: size_x * size_y * size_z,
            #[cfg(feature = "cuda")]
            grid_size_inv: 1.0 / (size_x * size_y * size_z) as f64,
            dxdydz,
        }
    }
}
