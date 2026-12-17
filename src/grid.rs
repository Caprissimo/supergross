mod cpu;
#[cfg(feature = "cuda")]
mod gpu;

pub(crate) use cpu::{Grid1D, Grid2D, Grid3D, axis::Axis};
#[cfg(feature = "cuda")]
pub(crate) use gpu::{Grid1DGpu, Grid2DGpu, Grid3DGpu, axis::AxisGpu};
