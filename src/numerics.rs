mod integration;
mod normalization;

pub(crate) use integration::{integrate_map, integrate_map2};
pub(crate) use normalization::component_norm_sqr;
pub(crate) use normalization::normalize_component;
