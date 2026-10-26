mod cpu;
#[cfg(feature = "cuda")]
mod gpu;

pub(crate) use cpu::{OneComponent, TwoComponents};
#[cfg(feature = "cuda")]
pub(crate) use gpu::{
    OneComponentGpu, TwoComponentsGpu, copy_psi_dtoh, copy_psi_htod,
};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ComponentId {
    First,
    Second,
}
