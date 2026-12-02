use thiserror::Error;

pub type Result<T> = std::result::Result<T, SupergrossError>;

#[derive(Debug, Error)]
#[non_exhaustive]
pub enum SupergrossError {
    #[cfg(feature = "cuda")]
    #[error("cuBLAS error: {0}")]
    CuBlas(#[from] cudarc::cublas::result::CublasError),
    #[cfg(feature = "cuda")]
    #[error("CUDA kernel compilation failed: {0}")]
    CudaCompile(#[from] cudarc::nvrtc::CompileError),
    #[cfg(feature = "cuda")]
    #[error("CUDA driver error: {0}")]
    CudaDriver(#[from] cudarc::driver::result::DriverError),
    #[cfg(feature = "cuda")]
    #[error("cuFFT error: {0}")]
    CuFft(#[from] cudarc::cufft::result::CufftError),
    #[error("evolve method has not been set")]
    EvolveMethodNotSet,
    #[error("evolve monitor has not been set")]
    EvolveMonitorNotSet,
    #[error("ground-state constraints can not be combined with a frame")]
    GroundStateConstraintWithFrame,
    #[error("ground_state method has not been set")]
    GroundStateMethodNotSet,
    #[error("ground-state monitor has not been set")]
    GroundStateMonitorNotSet,
    #[error("invalid {name}: {reason}")]
    InvalidArgument {
        name: &'static str,
        reason: &'static str,
    },
    #[cfg(feature = "plot")]
    #[error("no monitor records are available")]
    NoMonitorRecords,
    #[error("normalization failed: {reason}")]
    NormalizationFailed { reason: &'static str },
    #[cfg(feature = "plot")]
    #[error("plotting failed: {0}")]
    Plot(String),
    #[error("residual computation failed: {reason}")]
    ResidualComputationFailed { reason: &'static str },
    #[error("evolution method is not supported for this system")]
    UnsupportedEvolveMethod,
    #[error("ground-state method is not supported for this system")]
    UnsupportedGroundStateMethod,
}
