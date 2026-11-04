use std::fmt;

use crate::condensate::Condensate;
use crate::error::Result;
use crate::system::System3D1C;

#[derive(Debug, Clone, Copy)]
pub struct Observables3D1C {
    pub kinetic_energy: f64,
    pub trap_energy: f64,
    pub interaction_energy: f64,
    pub dipolar_energy: Option<f64>,
    pub total_energy: f64,
    pub chemical_potential: f64,
    pub position_axes: (f64, f64, f64),
    pub position_sqr_axes: (f64, f64, f64),
    pub position_sqr: f64,
    pub momentum_axes: (f64, f64, f64),
    pub momentum_sqr_axes: (f64, f64, f64),
    pub momentum_sqr: f64,
    pub norm_sqr: f64,
    pub residual: f64,
}

impl fmt::Display for Observables3D1C {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        enum Value {
            Scalar(f64),
            OptionalScalar(Option<f64>),
            Triple((f64, f64, f64)),
        }

        let decimals = f.precision().unwrap_or(6);
        let entries = [
            ("Kinetic energy:", Value::Scalar(self.kinetic_energy)),
            ("Trap energy:", Value::Scalar(self.trap_energy)),
            (
                "Interaction energy:",
                Value::Scalar(self.interaction_energy),
            ),
            (
                "Dipolar energy:",
                Value::OptionalScalar(self.dipolar_energy),
            ),
            ("Total energy:", Value::Scalar(self.total_energy)),
            (
                "Chemical potential:",
                Value::Scalar(self.chemical_potential),
            ),
            ("Position axes:", Value::Triple(self.position_axes)),
            (
                "Position squared axes:",
                Value::Triple(self.position_sqr_axes),
            ),
            ("Position squared:", Value::Scalar(self.position_sqr)),
            ("Momentum axes:", Value::Triple(self.momentum_axes)),
            (
                "Momentum squared axes:",
                Value::Triple(self.momentum_sqr_axes),
            ),
            ("Momentum squared:", Value::Scalar(self.momentum_sqr)),
            ("Norm squared:", Value::Scalar(self.norm_sqr)),
            ("Residual:", Value::Scalar(self.residual)),
        ];
        let signed = |value: f64| {
            if value.is_sign_negative() {
                format!("{value:.decimals$e}")
            } else {
                format!(" {value:.decimals$e}")
            }
        };
        let first_width = entries
            .iter()
            .filter_map(|(_, value)| match value {
                Value::Triple((x, _, _)) => Some(signed(*x).len()),
                Value::Scalar(_) | Value::OptionalScalar(_) => None,
            })
            .max()
            .unwrap_or(0);

        let second_width = entries
            .iter()
            .filter_map(|(_, value)| match value {
                Value::Triple((_, y, _)) => Some(signed(*y).len()),
                Value::Scalar(_) | Value::OptionalScalar(_) => None,
            })
            .max()
            .unwrap_or(0);

        for (index, (label, value)) in entries
            .iter()
            .filter(|(_, value)| !matches!(value, Value::OptionalScalar(None)))
            .enumerate()
        {
            if index > 0 {
                writeln!(f)?;
            }
            write!(f, "{label:<23}")?;
            match value {
                Value::Scalar(value) => {
                    write!(f, " {}", signed(*value))?;
                }
                Value::OptionalScalar(value) => {
                    if let Some(value) = value {
                        write!(f, " {}", signed(*value))?;
                    }
                }
                Value::Triple((x, y, z)) => {
                    write!(
                        f,
                        "({:<first_width$}, {:<second_width$}, {})",
                        signed(*x),
                        signed(*y),
                        signed(*z)
                    )?;
                }
            }
        }

        Ok(())
    }
}

impl Condensate<System3D1C> {
    pub fn observables(&mut self, time: f64) -> Result<Observables3D1C> {
        #[cfg(feature = "cuda")]
        if self.use_gpu_for_observables()? {
            return self.observables_gpu(time);
        }
        self.observables_cpu(time)
    }

    pub fn kinetic_energy(&mut self) -> Result<f64> {
        #[cfg(feature = "cuda")]
        if self.use_gpu_for_observables()? {
            return self.kinetic_energy_gpu();
        }
        Ok(self.kinetic_energy_cpu())
    }

    pub fn trap_energy(&mut self, time: f64) -> Result<f64> {
        #[cfg(feature = "cuda")]
        if self.use_gpu_for_observables()? {
            return self.trap_energy_gpu(time);
        }
        Ok(self.trap_energy_cpu(time))
    }

    pub fn interaction_energy(&mut self, time: f64) -> Result<f64> {
        #[cfg(feature = "cuda")]
        if self.use_gpu_for_observables()? {
            return self.interaction_energy_gpu(time);
        }
        Ok(self.interaction_energy_cpu(time))
    }

    pub fn dipolar_energy(&mut self, time: f64) -> Result<Option<f64>> {
        if self.dipolar_interaction.is_none() {
            return Ok(None);
        }
        #[cfg(feature = "cuda")]
        if self.use_gpu_for_observables()? {
            return self.dipolar_energy_gpu(time);
        }
        self.dipolar_energy_cpu(time)
    }

    pub fn interaction_potential_integral(&mut self, time: f64) -> Result<f64> {
        #[cfg(feature = "cuda")]
        if self.use_gpu_for_observables()? {
            return self.interaction_potential_integral_gpu(time);
        }
        Ok(self.interaction_potential_integral_cpu(time))
    }

    pub fn total_energy(&mut self, time: f64) -> Result<f64> {
        #[cfg(feature = "cuda")]
        if self.use_gpu_for_observables()? {
            return self.total_energy_gpu(time);
        }
        self.total_energy_cpu(time)
    }

    pub fn chemical_potential(&mut self, time: f64) -> Result<f64> {
        #[cfg(feature = "cuda")]
        if self.use_gpu_for_observables()? {
            return self.chemical_potential_gpu(time);
        }
        self.chemical_potential_cpu(time)
    }

    pub fn position_axes(&mut self) -> Result<(f64, f64, f64)> {
        #[cfg(feature = "cuda")]
        if self.use_gpu_for_observables()? {
            return self.position_axes_gpu();
        }
        Ok(self.position_axes_cpu())
    }

    pub fn position_sqr_axes(&mut self) -> Result<(f64, f64, f64)> {
        #[cfg(feature = "cuda")]
        if self.use_gpu_for_observables()? {
            return self.position_sqr_axes_gpu();
        }
        Ok(self.position_sqr_axes_cpu())
    }

    pub fn position_sqr(&mut self) -> Result<f64> {
        #[cfg(feature = "cuda")]
        if self.use_gpu_for_observables()? {
            return self.position_sqr_gpu();
        }
        Ok(self.position_sqr_cpu())
    }

    pub fn momentum_axes(&mut self) -> Result<(f64, f64, f64)> {
        #[cfg(feature = "cuda")]
        if self.use_gpu_for_observables()? {
            return self.momentum_axes_gpu();
        }
        Ok(self.momentum_axes_cpu())
    }

    pub fn momentum_sqr_axes(&mut self) -> Result<(f64, f64, f64)> {
        #[cfg(feature = "cuda")]
        if self.use_gpu_for_observables()? {
            return self.momentum_sqr_axes_gpu();
        }
        Ok(self.momentum_sqr_axes_cpu())
    }

    pub fn momentum_sqr(&mut self) -> Result<f64> {
        #[cfg(feature = "cuda")]
        if self.use_gpu_for_observables()? {
            return self.momentum_sqr_gpu();
        }
        Ok(self.momentum_sqr_cpu())
    }

    pub fn norm_sqr(&mut self) -> Result<f64> {
        #[cfg(feature = "cuda")]
        if self.use_gpu_for_observables()? {
            return self.norm_sqr_gpu();
        }
        Ok(self.norm_sqr_cpu())
    }

    pub fn residual(&mut self, time: f64) -> Result<f64> {
        #[cfg(feature = "cuda")]
        if self.use_gpu_for_observables()? {
            return self.residual_gpu(time);
        }
        self.residual_cpu(time)
    }
}
