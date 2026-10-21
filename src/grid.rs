mod cpu;
#[cfg(feature = "cuda")]
mod gpu;

pub(crate) use cpu::{Grid1D, Grid2D};
#[cfg(feature = "cuda")]
pub(crate) use gpu::Grid1DGpu;
