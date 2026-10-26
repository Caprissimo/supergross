use super::axis::Axis;

pub struct Grid3D {
    pub(crate) x: Axis,
    pub(crate) y: Axis,
    pub(crate) z: Axis,
    #[cfg(feature = "cuda")]
    pub(crate) n: usize,
    #[cfg(feature = "cuda")]
    pub(crate) n_inv: f64,
    pub(crate) dxdydz: f64,
}

impl Grid3D {
    pub(crate) fn new(n: (usize, usize, usize), l: (f64, f64, f64)) -> Self {
        let (nx, ny, nz) = n;
        let (lx, ly, lz) = l;
        let dxdydz = (lx / nx as f64) * (ly / ny as f64) * (lz / nz as f64);

        Self {
            x: Axis::new(nx, lx),
            y: Axis::new(ny, ly),
            z: Axis::new(nz, lz),
            #[cfg(feature = "cuda")]
            n: nx * ny * nz,
            #[cfg(feature = "cuda")]
            n_inv: 1.0 / (nx * ny * nz) as f64,
            dxdydz,
        }
    }
}
