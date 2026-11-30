mod sys_1d1c;
mod sys_1d2c;
mod sys_2d1c;
mod sys_2d2c;
mod sys_3d1c;
mod sys_3d2c;

use std::sync::Arc;

pub struct MovingFrame1D {
    pub(crate) velocity: Arc<dyn Fn(f64) -> f64 + Send + Sync>,
}

pub struct RotatingFrame2D {
    pub(crate) omega: Arc<dyn Fn(f64) -> f64 + Send + Sync>,
}

pub struct RotatingFrame3D {
    pub(crate) omega: Arc<dyn Fn(f64) -> (f64, f64, f64) + Send + Sync>,
}
