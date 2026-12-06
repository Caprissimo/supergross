use thiserror::Error;

pub type Result<T> = std::result::Result<T, SuperGrossError>;

#[derive(Debug, Error)]
#[non_exhaustive]
/// Errors returned by SuperGross operations.
pub enum SuperGrossError {
    #[cfg(feature = "cuda")]
    #[error("cuBLAS error: {0}")]
    /// A cuBLAS operation failed.
    CuBlas(#[from] cudarc::cublas::result::CublasError),
    #[cfg(feature = "cuda")]
    #[error("CUDA kernel compilation failed: {0}")]
    /// CUDA kernel compilation failed.
    CudaCompile(#[from] cudarc::nvrtc::CompileError),
    #[cfg(feature = "cuda")]
    #[error("CUDA driver error: {0}")]
    /// A CUDA driver operation failed.
    CudaDriver(#[from] cudarc::driver::result::DriverError),
    #[cfg(feature = "cuda")]
    #[error("cuFFT error: {0}")]
    /// A cuFFT operation failed.
    CuFft(#[from] cudarc::cufft::result::CufftError),
    #[error("evolve method has not been set")]
    /// `evolve()` was called without setting an evolve method.
    EvolveMethodNotSet,
    #[error("evolve monitor has not been set")]
    /// An operation requiring an evolve monitor failed.
    EvolveMonitorNotSet,
    #[error("ground-state constraints can not be combined with a frame")]
    /// Ground-state computation was requested with both a constraint and a frame.
    GroundStateConstraintWithFrame,
    #[error("ground_state method has not been set")]
    /// `ground_state()` was called without setting a ground-state method.
    GroundStateMethodNotSet,
    #[error("ground-state monitor has not been set")]
    /// An operation requiring a ground-state monitor failed.
    GroundStateMonitorNotSet,
    #[error("invalid {name}: {reason}")]
    /// An argument failed validation.
    InvalidArgument {
        /// Name of the invalid argument.
        name: &'static str,
        /// Reason the argument is invalid.
        reason: &'static str,
    },
    #[error("I/O error: {0}")]
    /// A file operation or order-parameter decoding failed.
    Io(#[from] std::io::Error),
    #[cfg(feature = "plot")]
    #[error("no monitor records are available")]
    /// A record plot was requested without monitor records.
    NoMonitorRecords,
    #[error("normalization failed: {reason}")]
    /// The order parameter could not be normalized.
    NormalizationFailed {
        /// Reason normalization failed.
        reason: &'static str,
    },
    #[cfg(feature = "plot")]
    #[error("plotting failed: {0}")]
    /// A plot could not be rendered or saved.
    Plot(String),
    #[error("residual computation failed: {reason}")]
    /// A residual could not be computed.
    ResidualComputationFailed {
        /// Reason the residual could not be computed.
        reason: &'static str,
    },
    #[error("evolve method is not supported for this system")]
    /// The selected evolve method is unsupported for the system.
    UnsupportedEvolveMethod,
    #[error("ground-state method is not supported for this system")]
    /// The selected ground-state method is unsupported for the system.
    UnsupportedGroundStateMethod,
}
