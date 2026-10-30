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
pub enum InitializationBackend {
    Cpu,
    #[cfg(feature = "cuda")]
    Gpu,
    #[default]
    Auto,
}

impl<S: System> Condensate<S> {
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
