use std::fmt;

use crate::condensate::Condensate;
use crate::error::Result;
use crate::system::System1D1C;

#[derive(Debug, Clone, Copy)]
pub struct Observables1D1C {
    pub kinetic_energy: f64,
    pub trap_energy: f64,
    pub interaction_energy: f64,
    pub total_energy: f64,
    pub chemical_potential: f64,
    pub position: f64,
    pub position_sqr: f64,
    pub momentum: f64,
    pub momentum_sqr: f64,
    pub norm_sqr: f64,
    pub residual: f64,
}

impl fmt::Display for Observables1D1C {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let decimals = f.precision().unwrap_or(6);
        let entries = [
            ("Kinetic energy:", self.kinetic_energy),
            ("Trap energy:", self.trap_energy),
            ("Interaction energy:", self.interaction_energy),
            ("Total energy:", self.total_energy),
            ("Chemical potential:", self.chemical_potential),
            ("Position:", self.position),
            ("Position squared:", self.position_sqr),
            ("Momentum:", self.momentum),
            ("Momentum squared:", self.momentum_sqr),
            ("Norm squared:", self.norm_sqr),
            ("Residual:", self.residual),
        ];

        for (index, (label, value)) in entries.iter().enumerate() {
            if index > 0 {
                writeln!(f)?;
            }
            write!(f, "{label:<20}")?;
            if !value.is_sign_negative() {
                write!(f, " ")?;
            }
            write!(f, "{value:.decimals$e}")?;
        }

        Ok(())
    }
}

impl Condensate<System1D1C> {
    pub fn observables(&mut self, time: f64) -> Result<Observables1D1C> {
        #[cfg(feature = "cuda")]
        if self.use_gpu_for_observables()? {
            return self.observables_gpu(time);
        }
        Ok(self.observables_cpu(time))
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
        Ok(self.total_energy_cpu(time))
    }

    pub fn chemical_potential(&mut self, time: f64) -> Result<f64> {
        #[cfg(feature = "cuda")]
        if self.use_gpu_for_observables()? {
            return self.chemical_potential_gpu(time);
        }
        Ok(self.chemical_potential_cpu(time))
    }

    pub fn position(&mut self) -> Result<f64> {
        #[cfg(feature = "cuda")]
        if self.use_gpu_for_observables()? {
            return self.position_gpu();
        }
        Ok(self.position_cpu())
    }

    pub fn position_sqr(&mut self) -> Result<f64> {
        #[cfg(feature = "cuda")]
        if self.use_gpu_for_observables()? {
            return self.position_sqr_gpu();
        }
        Ok(self.position_sqr_cpu())
    }

    pub fn momentum(&mut self) -> Result<f64> {
        #[cfg(feature = "cuda")]
        if self.use_gpu_for_observables()? {
            return self.momentum_gpu();
        }
        Ok(self.momentum_cpu())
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
            return self.residual_gpu(time, true);
        }
        Ok(self.residual_cpu(time))
    }
}
