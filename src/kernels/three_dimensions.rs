pub(super) const ANGULAR_MOMENTUM_3D_SOURCE: &str = include_str!(concat!(
    env!("CARGO_MANIFEST_DIR"),
    "/kernels/observables/angular_momentum/three_dimensions.cu"
));
