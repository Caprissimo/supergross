mod cpu;
#[cfg(feature = "cuda")]
mod gpu;

pub(crate) use cpu::{OneComponent, TwoComponents};
#[cfg(feature = "cuda")]
pub(crate) use gpu::{ComponentsGpu, OneComponentGpu, TwoComponentsGpu};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ComponentId {
    First,
    Second,
}
