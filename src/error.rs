use thiserror::Error;

pub type Result<T> = std::result::Result<T, SupergrossError>;

#[derive(Debug, Error)]
pub enum SupergrossError {
    #[error("ground_state method has not been set")]
    GroundStateMethodNotSet,
}
