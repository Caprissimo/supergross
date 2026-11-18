mod sys_2d1c;
mod sys_2d2c;

use std::sync::Arc;

pub struct RotatingFrame2D {
    pub(crate) omega: Arc<dyn Fn(f64) -> f64 + Send + Sync>,
}
