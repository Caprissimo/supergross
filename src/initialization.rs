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
use crate::error::{Result, SuperGrossError};
use crate::system::System;
use crate::validation::positive_finite;

fn validate_gaussian_modes(
    widths: &[(&'static str, f64)],
    coefficients: &[f64],
) -> Result<()> {
    for &(name, omega) in widths {
        positive_finite(name, omega)?;
    }
    if coefficients.iter().any(|c| !c.is_finite())
        || !coefficients.iter().any(|&c| c != 0.0)
    {
        return Err(SuperGrossError::InvalidArgument {
            name: "coefficients",
            reason: "must be finite with at least one nonzero entry",
        });
    }

    Ok(())
}

fn azimuthal_mode_weight_ratios(
    (omega_x, omega_y): (f64, f64),
    coefficient_count: usize,
) -> Vec<f64> {
    let root_mean = omega_x.midpoint(omega_y).sqrt();
    std::iter::once(1.0)
        .chain((1..coefficient_count).map(|n| root_mean / (n as f64).sqrt()))
        .collect()
}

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
    /// Selects the backend for subsequent order-parameter initialization.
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
