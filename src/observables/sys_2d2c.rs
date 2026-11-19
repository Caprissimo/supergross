use std::fmt;

use crate::components::ComponentId;
use crate::condensate::Condensate;
use crate::error::Result;
use crate::system::System2D2C;

#[derive(Debug, Default, Clone, Copy)]
pub struct ComponentObservables2D {
    pub kinetic_energy: f64,
    pub trap_energy: f64,
    pub chemical_potential: f64,
    pub angular_momentum: f64,
    pub position_axes: (f64, f64),
    pub position_sqr_axes: (f64, f64),
    pub position_sqr: f64,
    pub momentum_axes: (f64, f64),
    pub momentum_sqr_axes: (f64, f64),
    pub momentum_sqr: f64,
    pub norm_sqr: f64,
    pub residual: f64,
    pub residual_constraint: Option<f64>,
}

impl fmt::Display for ComponentObservables2D {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        enum Value {
            Scalar(f64),
            OptionalScalar(Option<f64>),
            Pair((f64, f64)),
        }

        let decimals = f.precision().unwrap_or(6);
        let entries = [
            ("Kinetic energy:", Value::Scalar(self.kinetic_energy)),
            ("Trap energy:", Value::Scalar(self.trap_energy)),
            (
                "Chemical potential:",
                Value::Scalar(self.chemical_potential),
            ),
            ("Angular momentum:", Value::Scalar(self.angular_momentum)),
            ("Position axes:", Value::Pair(self.position_axes)),
            (
                "Position squared axes:",
                Value::Pair(self.position_sqr_axes),
            ),
            ("Position squared:", Value::Scalar(self.position_sqr)),
            ("Momentum axes:", Value::Pair(self.momentum_axes)),
            (
                "Momentum squared axes:",
                Value::Pair(self.momentum_sqr_axes),
            ),
            ("Momentum squared:", Value::Scalar(self.momentum_sqr)),
            ("Norm squared:", Value::Scalar(self.norm_sqr)),
            ("Residual:", Value::Scalar(self.residual)),
            (
                "Residual constraint:",
                Value::OptionalScalar(self.residual_constraint),
            ),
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
                Value::Pair((x, _)) => Some(signed(*x).len()),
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
                Value::Pair((x, y)) => {
                    write!(
                        f,
                        "({:<first_width$}, {})",
                        signed(*x),
                        signed(*y)
                    )?;
                }
            }
        }

        Ok(())
    }
}

#[derive(Debug, Default, Clone, Copy)]
pub struct Observables2D2C {
    pub component1: ComponentObservables2D,
    pub component2: ComponentObservables2D,
    pub interaction_energy: f64,
    pub total_energy: f64,
    pub total_energy_rotating: Option<f64>,
}

impl fmt::Display for Observables2D2C {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let decimals = f.precision().unwrap_or(6);
        write!(
            f,
            "Component 1:\n{:.decimals$}\n\nComponent 2:\n{:.decimals$}",
            self.component1, self.component2
        )?;
        let entries = [
            ("Interaction energy:", Some(self.interaction_energy)),
            ("Total energy:", Some(self.total_energy)),
            ("Total energy rotating:", self.total_energy_rotating),
        ];
        for (index, (label, value)) in entries
            .iter()
            .filter_map(|(label, value)| value.map(|value| (label, value)))
            .enumerate()
        {
            if index == 0 {
                writeln!(f)?;
            }
            writeln!(f)?;
            write!(f, "{label:<23} ")?;
            if !value.is_sign_negative() {
                write!(f, " ")?;
            }
            write!(f, "{value:.decimals$e}")?;
        }

        Ok(())
    }
}

impl Condensate<System2D2C> {
    pub fn observables(&mut self, time: f64) -> Result<Observables2D2C> {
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

    pub fn total_energy_rotating(&mut self, time: f64) -> Result<Option<f64>> {
        #[cfg(feature = "cuda")]
        if self.use_gpu_for_observables()? {
            return self.total_energy_rotating_gpu(time);
        }
        Ok(self.total_energy_rotating_cpu(time))
    }

    pub fn angular_momentum(&mut self, component: ComponentId) -> Result<f64> {
        #[cfg(feature = "cuda")]
        if self.use_gpu_for_observables()? {
            return self.angular_momentum_gpu(component);
        }
        Ok(self.angular_momentum_cpu(component))
    }

    pub fn position_axes(
        &mut self,
        component: ComponentId,
    ) -> Result<(f64, f64)> {
        #[cfg(feature = "cuda")]
        if self.use_gpu_for_observables()? {
            return self.position_axes_gpu(component);
        }
        Ok(self.position_axes_cpu(component))
    }

    pub fn position_sqr_axes(
        &mut self,
        component: ComponentId,
    ) -> Result<(f64, f64)> {
        #[cfg(feature = "cuda")]
        if self.use_gpu_for_observables()? {
            return self.position_sqr_axes_gpu(component);
        }
        Ok(self.position_sqr_axes_cpu(component))
    }

    pub fn position_sqr(&mut self, component: ComponentId) -> Result<f64> {
        #[cfg(feature = "cuda")]
        if self.use_gpu_for_observables()? {
            return self.position_sqr_gpu(component);
        }
        Ok(self.position_sqr_cpu(component))
    }

    pub fn momentum_axes(
        &mut self,
        component: ComponentId,
    ) -> Result<(f64, f64)> {
        #[cfg(feature = "cuda")]
        if self.use_gpu_for_observables()? {
            return self.momentum_axes_gpu(component);
        }
        Ok(self.momentum_axes_cpu(component))
    }

    pub fn momentum_sqr_axes(
        &mut self,
        component: ComponentId,
    ) -> Result<(f64, f64)> {
        #[cfg(feature = "cuda")]
        if self.use_gpu_for_observables()? {
            return self.momentum_sqr_axes_gpu(component);
        }
        Ok(self.momentum_sqr_axes_cpu(component))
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
        let omega = self.frame.as_ref().map(|frame| (frame.omega)(time));
        #[cfg(feature = "cuda")]
        if self.use_gpu_for_observables()? {
            return self.residual_gpu(component, time, omega);
        }
        Ok(self.residual_cpu(component, time, omega))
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
