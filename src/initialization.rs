mod cpu;
#[cfg(feature = "cuda")]
mod gpu;
mod sys_1d1c;
mod sys_1d2c;
mod sys_2d1c;
mod sys_2d2c;
mod sys_3d1c;
mod sys_3d2c;

use crate::condensate::Condensate;
use crate::system::System;

#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
/// Selects where subsequent order-parameter initialization runs.
///
/// In builds without the [`cuda`](crate#features) feature, initialization runs
/// on the CPU.
pub enum InitializationBackend {
    /// Run initialization on the CPU.
    Cpu,
    #[cfg(feature = "cuda")]
    /// Run initialization on the GPU.
    Gpu,
    #[default]
    /// Use the GPU (if available) unless the CPU copy of the order parameter is newer.
    Auto,
}

impl<S: System> Condensate<S> {
    /// Selects the backend for subsequent `initialize_psi` calls.
    ///
    /// The default is [`InitializationBackend::Auto`]. In builds without the
    /// [`cuda`](crate#features) feature, initialization always runs on the CPU.
    pub fn set_initialization_backend(
        &mut self,
        backend: InitializationBackend,
    ) {
        #[cfg(feature = "cuda")]
        {
            self.initialization_backend = backend;
        }
        #[cfg(not(feature = "cuda"))]
        let _ = backend;
    }
}
