mod integration;
mod normalization;

pub(crate) use integration::{integrate_map, integrate_map2};
pub(crate) use normalization::{
    component_norm_sqr_cpu, normalize_component_cpu,
};

pub(crate) const MIN_PAR_LEN: usize = 1024;
