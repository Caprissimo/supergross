use std::fmt;

use super::display::{DisplayColumns, Value};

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
    pub total_energy_rotating: Option<f64>,
    pub chemical_potential: f64,
    pub chemical_potential_constraint: Option<f64>,
    pub angular_momentum_axes: (f64, f64, f64),
    pub position_axes: (f64, f64, f64),
    pub position_sqr_axes: (f64, f64, f64),
    pub position_sqr: f64,
    pub momentum_axes: (f64, f64, f64),
    pub momentum_sqr_axes: (f64, f64, f64),
    pub momentum_sqr: f64,
    pub norm_sqr: f64,
    pub residual: f64,
    pub residual_constraint: Option<f64>,
}

impl fmt::Display for Observables3D1C {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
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
                "Total energy rotating:",
                Value::OptionalScalar(self.total_energy_rotating),
            ),
            (
                "Chemical potential:",
                Value::Scalar(self.chemical_potential),
            ),
            (
                "Chemical potential constraint:",
                Value::OptionalScalar(self.chemical_potential_constraint),
            ),
            (
                "Angular momentum axes:",
                Value::Triple(self.angular_momentum_axes),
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
            (
                "Residual constraint:",
                Value::OptionalScalar(self.residual_constraint),
            ),
        ];
        DisplayColumns::new(f, &[&entries]).write_entries(f, &entries)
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

    pub fn total_energy_rotating(&mut self, time: f64) -> Result<Option<f64>> {
        #[cfg(feature = "cuda")]
        if self.use_gpu_for_observables()? {
            return self.total_energy_rotating_gpu(time);
        }
        self.total_energy_rotating_cpu(time)
    }

    pub fn chemical_potential(&mut self, time: f64) -> Result<f64> {
        #[cfg(feature = "cuda")]
        if self.use_gpu_for_observables()? {
            return self.chemical_potential_gpu(time);
        }
        self.chemical_potential_cpu(time)
    }

    pub fn chemical_potential_constraint(
        &mut self,
        time: f64,
    ) -> Result<Option<f64>> {
        #[cfg(feature = "cuda")]
        if self.use_gpu_for_observables()? {
            return self.chemical_potential_constraint_gpu(time);
        }
        self.chemical_potential_constraint_cpu(time)
    }

    pub fn angular_momentum_axes(&mut self) -> Result<(f64, f64, f64)> {
        #[cfg(feature = "cuda")]
        if self.use_gpu_for_observables()? {
            return self.angular_momentum_axes_gpu();
        }
        Ok(self.angular_momentum_axes_cpu())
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
        let omega = self.frame.as_ref().map(|frame| (frame.omega)(time));
        #[cfg(feature = "cuda")]
        if self.use_gpu_for_observables()? {
            return self.residual_gpu(time, omega);
        }
        self.residual_cpu(time, omega)
    }

    pub fn residual_constraint(&mut self, time: f64) -> Result<Option<f64>> {
        #[cfg(feature = "cuda")]
        if self.use_gpu_for_observables()? {
            return self.residual_constraint_gpu(time);
        }
        self.residual_constraint_cpu(time)
    }
}
