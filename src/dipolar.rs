mod cpu;
#[cfg(feature = "cuda")]
mod gpu;
mod sys_3d1c;

pub(crate) use sys_3d1c::CUTOFF_EXPANSION_THRESHOLD;
pub(crate) use sys_3d1c::DipolarInteraction3D1C;
