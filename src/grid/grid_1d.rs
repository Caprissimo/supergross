use super::axis::Axis;

pub struct Grid1D {
    pub(crate) x: Axis,
}

impl Grid1D {
    pub(crate) fn new(nx: usize, lx: f64) -> Self {
        Self {
            x: Axis::new(nx, lx),
        }
    }
}
