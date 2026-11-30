mod scalar;
mod sys_1d1c;
mod sys_1d2c;
mod sys_2d1c;
mod sys_2d2c;
mod sys_3d1c;
mod sys_3d2c;
mod vector3;

pub use scalar::Constraint;
pub(crate) use scalar::ConstraintScalar;
pub use vector3::Constraint3D;
pub(crate) use vector3::ConstraintVector3;
