use thiserror::Error;

pub type Result<T> = std::result::Result<T, SupergrossError>;

#[derive(Debug, Error)]
pub enum SupergrossError {
    #[error("invalid {name}: {reason}")]
    InvalidArgument {
        name: &'static str,
        reason: &'static str,
    },
    #[error("normalization failed: {reason}")]
    NormalizationFailed { reason: &'static str },
    #[error("ground_state method has not been set")]
    GroundStateMethodNotSet,
}
