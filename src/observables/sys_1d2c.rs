use std::fmt;

use super::display::{DisplayColumns, Value};

use crate::components::ComponentId;
use crate::condensate::Condensate;
use crate::error::Result;
use crate::system::System1D2C;

#[derive(Debug, Clone, Copy)]
pub struct ComponentObservables1D {
    pub kinetic_energy: f64,
    pub trap_energy: f64,
    pub chemical_potential: f64,
    pub chemical_potential_constraint: Option<f64>,
    pub position: f64,
    pub position_sqr: f64,
    pub momentum: f64,
    pub momentum_sqr: f64,
    pub norm_sqr: f64,
    pub residual: f64,
    pub residual_constraint: Option<f64>,
}

impl ComponentObservables1D {
    fn entries(&self) -> [(&'static str, Value); 11] {
        [
            ("Kinetic energy:", Value::Scalar(self.kinetic_energy)),
            ("Trap energy:", Value::Scalar(self.trap_energy)),
            (
                "Chemical potential:",
                Value::Scalar(self.chemical_potential),
            ),
            (
                "Chemical potential constraint:",
                Value::OptionalScalar(self.chemical_potential_constraint),
            ),
            ("Position:", Value::Scalar(self.position)),
            ("Position squared:", Value::Scalar(self.position_sqr)),
            ("Momentum:", Value::Scalar(self.momentum)),
            ("Momentum squared:", Value::Scalar(self.momentum_sqr)),
            ("Norm squared:", Value::Scalar(self.norm_sqr)),
            ("Residual:", Value::Scalar(self.residual)),
            (
                "Residual constraint:",
                Value::OptionalScalar(self.residual_constraint),
            ),
        ]
    }
}

impl fmt::Display for ComponentObservables1D {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let entries = self.entries();
        DisplayColumns::new(f, &[&entries]).write_entries(f, &entries)
    }
}

#[derive(Debug, Clone, Copy)]
pub struct Observables1D2C {
    pub component1: ComponentObservables1D,
    pub component2: ComponentObservables1D,
    pub interaction_energy: f64,
    pub total_energy: f64,
    pub total_energy_moving: Option<f64>,
}

impl fmt::Display for Observables1D2C {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let component1 = self.component1.entries();
        let component2 = self.component2.entries();
        let entries = [
            (
                "Interaction energy:",
                Value::Scalar(self.interaction_energy),
            ),
            ("Total energy:", Value::Scalar(self.total_energy)),
            (
                "Total energy moving:",
                Value::OptionalScalar(self.total_energy_moving),
            ),
        ];
        let columns =
            DisplayColumns::new(f, &[&component1, &component2, &entries]);
        writeln!(f, "Component 1:")?;
        columns.write_entries(f, &component1)?;
        writeln!(f, "\n\nComponent 2:")?;
        columns.write_entries(f, &component2)?;
        write!(f, "\n\n")?;
        columns.write_entries(f, &entries)
    }
}

impl Condensate<System1D2C> {
    pub fn observables(&mut self, time: f64) -> Result<Observables1D2C> {
        #[cfg(feature = "cuda")]
        if self.use_gpu_for_observables()? {
            return self.observables_gpu(time);
        }
        Ok(self.observables_cpu(time))
    }

    pub fn kinetic_energy(&mut self, component: ComponentId) -> Result<f64> {
        #[cfg(feature = "cuda")]
        if self.use_gpu_for_observables()? {
            return self.kinetic_energy_gpu(component);
        }
        Ok(self.kinetic_energy_cpu(component))
    }

    pub fn trap_energy(
        &mut self,
        component: ComponentId,
        time: f64,
    ) -> Result<f64> {
        #[cfg(feature = "cuda")]
        if self.use_gpu_for_observables()? {
            return self.trap_energy_gpu(component, time);
        }
        Ok(self.trap_energy_cpu(component, time))
    }

    pub fn interaction_energy(&mut self, time: f64) -> Result<f64> {
        #[cfg(feature = "cuda")]
        if self.use_gpu_for_observables()? {
            return self.interaction_energy_gpu(time);
        }
        Ok(self.interaction_energy_cpu(time))
    }

    pub fn interaction_potential_integral(
        &mut self,
        component: ComponentId,
        time: f64,
    ) -> Result<f64> {
        #[cfg(feature = "cuda")]
        if self.use_gpu_for_observables()? {
            return self.interaction_potential_integral_gpu(component, time);
        }
        Ok(self.interaction_potential_integral_cpu(component, time))
    }

    pub fn total_energy(&mut self, time: f64) -> Result<f64> {
        #[cfg(feature = "cuda")]
        if self.use_gpu_for_observables()? {
            return self.total_energy_gpu(time);
        }
        Ok(self.total_energy_cpu(time))
    }

    pub fn total_energy_moving(&mut self, time: f64) -> Result<Option<f64>> {
        #[cfg(feature = "cuda")]
        if self.use_gpu_for_observables()? {
            return self.total_energy_moving_gpu(time);
        }
        Ok(self.total_energy_moving_cpu(time))
    }

    pub fn chemical_potential(
        &mut self,
        component: ComponentId,
        time: f64,
    ) -> Result<f64> {
        #[cfg(feature = "cuda")]
        if self.use_gpu_for_observables()? {
            return self.chemical_potential_gpu(component, time);
        }
        Ok(self.chemical_potential_cpu(component, time))
    }

    pub fn chemical_potential_constraint(
        &mut self,
        component: ComponentId,
        time: f64,
    ) -> Result<Option<f64>> {
        #[cfg(feature = "cuda")]
        if self.use_gpu_for_observables()? {
            return self.chemical_potential_constraint_gpu(component, time);
        }
        Ok(self.chemical_potential_constraint_cpu(component, time))
    }

    pub fn position(&mut self, component: ComponentId) -> Result<f64> {
        #[cfg(feature = "cuda")]
        if self.use_gpu_for_observables()? {
            return self.position_gpu(component);
        }
        Ok(self.position_cpu(component))
    }

    pub fn position_sqr(&mut self, component: ComponentId) -> Result<f64> {
        #[cfg(feature = "cuda")]
        if self.use_gpu_for_observables()? {
            return self.position_sqr_gpu(component);
        }
        Ok(self.position_sqr_cpu(component))
    }

    pub fn momentum(&mut self, component: ComponentId) -> Result<f64> {
        #[cfg(feature = "cuda")]
        if self.use_gpu_for_observables()? {
            return self.momentum_gpu(component);
        }
        Ok(self.momentum_cpu(component))
    }

    pub fn momentum_sqr(&mut self, component: ComponentId) -> Result<f64> {
        #[cfg(feature = "cuda")]
        if self.use_gpu_for_observables()? {
            return self.momentum_sqr_gpu(component);
        }
        Ok(self.momentum_sqr_cpu(component))
    }

    pub fn norm_sqr(&mut self, component: ComponentId) -> Result<f64> {
        #[cfg(feature = "cuda")]
        if self.use_gpu_for_observables()? {
            return self.norm_sqr_gpu(component);
        }
        Ok(self.norm_sqr_cpu(component))
    }

    pub fn residual(
        &mut self,
        component: ComponentId,
        time: f64,
    ) -> Result<f64> {
        let velocity = self
            .frame
            .as_ref()
            .map_or(0.0, |frame| (frame.velocity)(time));
        #[cfg(feature = "cuda")]
        if self.use_gpu_for_observables()? {
            return self.residual_gpu(component, time, velocity);
        }
        Ok(self.residual_cpu(component, time, velocity))
    }

    pub fn residual_constraint(
        &mut self,
        component: ComponentId,
        time: f64,
    ) -> Result<Option<f64>> {
        #[cfg(feature = "cuda")]
        if self.use_gpu_for_observables()? {
            return self.residual_constraint_gpu(component, time);
        }
        Ok(self.residual_constraint_cpu(component, time))
    }
}
