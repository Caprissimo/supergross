use std::fmt;

use super::display::{DisplayColumns, Value};

use crate::components::ComponentId;
use crate::condensate::Condensate;
use crate::error::Result;
use crate::system::System1D2C;

#[derive(Debug, Clone, Copy)]
#[non_exhaustive]
/// Observables for one component of a one-dimensional, two-component condensate.
///
/// Here $j$ denotes the selected component. Time-dependent quantities are
/// evaluated at the time passed to
/// [`Condensate1D2C::observables()`](crate::Condensate1D2C::observables).
pub struct ComponentObservables1D {
    /// Kinetic energy:
    ///
    /// $$
    /// E_{\mathrm{kin},j} = \int dx\\,\psi_j^*(x)\left(-\frac{\partial_x^2}{2m_j}\right)\psi_j(x).
    /// $$
    pub kinetic_energy: f64,
    /// Trap energy:
    ///
    /// $$
    /// E_{\mathrm{trap},j}(t) = \int dx\\,V_{\mathrm{trap},j}(x,t)|\psi_j(x)|^2,
    /// $$
    ///
    /// where the trap potential $V_{\mathrm{trap},j}$ is set by
    /// [`set_trap()`](crate::Condensate1D2C::set_trap).
    pub trap_energy: f64,
    /// Chemical potential $\mu_j$:
    ///
    /// $$
    /// N_j\mu_j(t) = E_{\mathrm{kin},j} + E_{\mathrm{trap},j}(t) + \int dx\\,V_{\mathrm{int},j}(n_1,n_2,t)n_j - v(t)N_j\langle p\rangle_j,
    /// $$
    ///
    /// where $n_j = |\psi_j(x)|^2$, $N_j$ is defined by
    /// [`norm_sqr`](Self::norm_sqr), and the energies and mean momentum by
    /// [`kinetic_energy`](Self::kinetic_energy),
    /// [`trap_energy`](Self::trap_energy), and [`momentum`](Self::momentum).
    /// The interaction potential $V_{\mathrm{int},j}$ is set by
    /// [`set_interaction_gp()`](crate::Condensate1D2C::set_interaction_gp).
    /// The velocity $v(t)$ is set by
    /// [`set_moving_frame()`](crate::Condensate1D2C::set_moving_frame), and is
    /// zero if no moving frame is set.
    pub chemical_potential: f64,
    /// Chemical potential with $v(t) = v_{\mathrm{eff}}$ in
    /// [`chemical_potential`](Self::chemical_potential), where
    /// $v_{\mathrm{eff}}$ is the current effective velocity used by the
    /// ground-state momentum constraint, which is returned by
    /// [`ground_state_effective_velocity()`](crate::Condensate1D2C::ground_state_effective_velocity).
    /// Returns `None` if no ground-state momentum constraint is set.
    pub chemical_potential_constraint: Option<f64>,
    /// Mean position:
    ///
    /// $$
    /// \langle x\rangle_j = \frac{1}{N_j}\int dx\\,x|\psi_j(x)|^2,
    /// $$
    ///
    /// where $N_j$ is defined by [`norm_sqr`](Self::norm_sqr).
    pub position: f64,
    /// Mean squared position:
    ///
    /// $$
    /// \langle x^2\rangle_j = \frac{1}{N_j}\int dx\\,x^2|\psi_j(x)|^2,
    /// $$
    ///
    /// where $N_j$ is defined by [`norm_sqr`](Self::norm_sqr).
    pub position_sqr: f64,
    /// Mean momentum:
    ///
    /// $$
    /// \langle p\rangle_j = \frac{1}{N_j}\int dx\\,\psi_j^*(x)(-i\partial_x)\psi_j(x),
    /// $$
    ///
    /// where $N_j$ is defined by [`norm_sqr`](Self::norm_sqr).
    pub momentum: f64,
    /// Mean squared momentum:
    ///
    /// $$
    /// \langle p^2\rangle_j = \frac{1}{N_j}\int dx\\,\psi_j^*(x)(-\partial_x^2)\psi_j(x),
    /// $$
    ///
    /// where $N_j$ is defined by [`norm_sqr`](Self::norm_sqr).
    pub momentum_sqr: f64,
    /// Squared norm:
    ///
    /// $$
    /// N_j = \int dx\\,|\psi_j(x)|^2.
    /// $$
    pub norm_sqr: f64,
    /// Relative Gross–Pitaevskii residual:
    ///
    /// $$
    /// r_j(t) = \frac{\lVert H_j(t)\psi_j - \mu_j(t)\psi_j\rVert}{\lVert H_j(t)\psi_j\rVert},
    /// $$
    ///
    /// where $H_j(t)$ is the Gross–Pitaevskii operator for this component,
    /// including the moving-frame term if set, and $\mu_j(t)$ is defined by
    /// [`chemical_potential`](Self::chemical_potential).
    /// Returns zero if $\lVert H_j(t)\psi_j\rVert$ is zero.
    pub residual: f64,
    /// Relative residual with $v(t) = v_{\mathrm{eff}}$ in
    /// [`residual`](Self::residual), where $v_{\mathrm{eff}}$ is the current
    /// effective velocity used by the ground-state momentum constraint, which
    /// is returned by
    /// [`ground_state_effective_velocity()`](crate::Condensate1D2C::ground_state_effective_velocity).
    /// Returns `None` if no ground-state momentum constraint is set.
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
#[non_exhaustive]
/// Observables for a one-dimensional, two-component condensate.
///
/// Time-dependent quantities are evaluated at the time passed to
/// [`Condensate1D2C::observables()`](crate::Condensate1D2C::observables).
pub struct Observables1D2C {
    /// Observables for the first component.
    pub component1: ComponentObservables1D,
    /// Observables for the second component.
    pub component2: ComponentObservables1D,
    /// Interaction energy:
    ///
    /// $$
    /// E_{\mathrm{int}}(t) = \int dx\\,\mathcal{E}_{\mathrm{int}}(n_1,n_2,t),
    /// $$
    ///
    /// where $n_j = |\psi_j(x)|^2$ and the energy density
    /// $\mathcal{E}_{\mathrm{int}}$ is set by
    /// [`set_interaction_energy_density()`](crate::Condensate1D2C::set_interaction_energy_density).
    pub interaction_energy: f64,
    /// Total energy:
    ///
    /// $$
    /// E_{\mathrm{tot}}(t) = E_{\mathrm{kin},1} + E_{\mathrm{kin},2} + E_{\mathrm{trap},1}(t) + E_{\mathrm{trap},2}(t) + E_{\mathrm{int}}(t),
    /// $$
    ///
    /// where the component energies are defined by
    /// [`kinetic_energy`](ComponentObservables1D::kinetic_energy) and
    /// [`trap_energy`](ComponentObservables1D::trap_energy), and the shared
    /// interaction energy by [`interaction_energy`](Self::interaction_energy).
    pub total_energy: f64,
    /// Total energy in the moving frame:
    ///
    /// $$
    /// E_{\mathrm{tot}}^{\mathrm{mov}}(t) = E_{\mathrm{tot}}(t) - v(t)\left(N_1\langle p\rangle_1 + N_2\langle p\rangle_2\right),
    /// $$
    ///
    /// where $E_{\mathrm{tot}}(t)$ is defined by
    /// [`total_energy`](Self::total_energy), $N_j$ by
    /// [`norm_sqr`](ComponentObservables1D::norm_sqr), and $\langle p\rangle_j$
    /// by [`momentum`](ComponentObservables1D::momentum). The velocity
    /// $v(t)$ is set by [`set_moving_frame()`](crate::Condensate1D2C::set_moving_frame).
    /// Returns `None` if no moving frame is set.
    pub total_energy_moving: Option<f64>,
    /// Mean position across both components:
    ///
    /// $$
    /// \langle x\rangle = \frac{N_1\langle x\rangle_1 + N_2\langle x\rangle_2}{N_1 + N_2},
    /// $$
    ///
    /// where $\langle x\rangle_j$ is defined by
    /// [`position`](ComponentObservables1D::position) and $N_j$ by
    /// [`norm_sqr`](ComponentObservables1D::norm_sqr).
    pub mean_position: f64,
    /// Mean momentum across both components:
    ///
    /// $$
    /// \langle p\rangle = \frac{N_1\langle p\rangle_1 + N_2\langle p\rangle_2}{N_1 + N_2},
    /// $$
    ///
    /// where $\langle p\rangle_j$ is defined by
    /// [`momentum`](ComponentObservables1D::momentum) and $N_j$ by
    /// [`norm_sqr`](ComponentObservables1D::norm_sqr).
    pub mean_momentum: f64,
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
            ("Mean position:", Value::Scalar(self.mean_position)),
            ("Mean momentum:", Value::Scalar(self.mean_momentum)),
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
    /// Computes all [`Observables1D2C`] for the current order parameters at
    /// `time`.
    ///
    /// The specified time is used to evaluate time-dependent quantities.
    pub fn observables(&mut self, time: f64) -> Result<Observables1D2C> {
        #[cfg(feature = "cuda")]
        if self.use_gpu_for_observables()? {
            return self.observables_gpu(time);
        }
        self.observables_cpu(time)
    }

    /// Returns the selected component's kinetic energy defined by
    /// [`ComponentObservables1D::kinetic_energy`].
    pub fn kinetic_energy(&mut self, component: ComponentId) -> Result<f64> {
        #[cfg(feature = "cuda")]
        if self.use_gpu_for_observables()? {
            return self.kinetic_energy_gpu(component);
        }
        Ok(self.kinetic_energy_cpu(component))
    }

    /// Returns the selected component's trap energy defined by
    /// [`ComponentObservables1D::trap_energy`] at `time`.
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

    /// Returns the selected component's chemical potential defined by
    /// [`ComponentObservables1D::chemical_potential`] at `time`.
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

    /// Returns the selected component's constrained chemical potential defined
    /// by [`ComponentObservables1D::chemical_potential_constraint`] at `time`.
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

    /// Returns the selected component's mean position defined by
    /// [`ComponentObservables1D::position`].
    pub fn position(&mut self, component: ComponentId) -> Result<f64> {
        #[cfg(feature = "cuda")]
        if self.use_gpu_for_observables()? {
            return self.position_gpu(component);
        }
        Ok(self.position_cpu(component))
    }

    /// Returns the selected component's mean squared position defined by
    /// [`ComponentObservables1D::position_sqr`].
    pub fn position_sqr(&mut self, component: ComponentId) -> Result<f64> {
        #[cfg(feature = "cuda")]
        if self.use_gpu_for_observables()? {
            return self.position_sqr_gpu(component);
        }
        Ok(self.position_sqr_cpu(component))
    }

    /// Returns the selected component's mean momentum defined by
    /// [`ComponentObservables1D::momentum`].
    pub fn momentum(&mut self, component: ComponentId) -> Result<f64> {
        #[cfg(feature = "cuda")]
        if self.use_gpu_for_observables()? {
            return self.momentum_gpu(component);
        }
        Ok(self.momentum_cpu(component))
    }

    /// Returns the selected component's mean squared momentum defined by
    /// [`ComponentObservables1D::momentum_sqr`].
    pub fn momentum_sqr(&mut self, component: ComponentId) -> Result<f64> {
        #[cfg(feature = "cuda")]
        if self.use_gpu_for_observables()? {
            return self.momentum_sqr_gpu(component);
        }
        Ok(self.momentum_sqr_cpu(component))
    }

    /// Returns the selected component's squared norm defined by
    /// [`ComponentObservables1D::norm_sqr`].
    pub fn norm_sqr(&mut self, component: ComponentId) -> Result<f64> {
        #[cfg(feature = "cuda")]
        if self.use_gpu_for_observables()? {
            return self.norm_sqr_gpu(component);
        }
        Ok(self.norm_sqr_cpu(component))
    }

    /// Returns the selected component's relative residual defined by
    /// [`ComponentObservables1D::residual`] at `time`.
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
        self.residual_cpu(component, time, velocity)
    }

    /// Returns the selected component's constrained relative residual defined
    /// by [`ComponentObservables1D::residual_constraint`] at `time`.
    pub fn residual_constraint(
        &mut self,
        component: ComponentId,
        time: f64,
    ) -> Result<Option<f64>> {
        #[cfg(feature = "cuda")]
        if self.use_gpu_for_observables()? {
            return self.residual_constraint_gpu(component, time);
        }
        self.residual_constraint_cpu(component, time)
    }

    /// Returns the interaction energy defined by
    /// [`Observables1D2C::interaction_energy`] at `time`.
    pub fn interaction_energy(&mut self, time: f64) -> Result<f64> {
        #[cfg(feature = "cuda")]
        if self.use_gpu_for_observables()? {
            return self.interaction_energy_gpu(time);
        }
        Ok(self.interaction_energy_cpu(time))
    }

    /// Returns the total energy defined by [`Observables1D2C::total_energy`]
    /// at `time`.
    pub fn total_energy(&mut self, time: f64) -> Result<f64> {
        #[cfg(feature = "cuda")]
        if self.use_gpu_for_observables()? {
            return self.total_energy_gpu(time);
        }
        Ok(self.total_energy_cpu(time))
    }

    /// Returns the total energy in the moving frame defined by
    /// [`Observables1D2C::total_energy_moving`] at `time`.
    pub fn total_energy_moving(&mut self, time: f64) -> Result<Option<f64>> {
        #[cfg(feature = "cuda")]
        if self.use_gpu_for_observables()? {
            return self.total_energy_moving_gpu(time);
        }
        Ok(self.total_energy_moving_cpu(time))
    }

    /// Returns the mean position defined by [`Observables1D2C::mean_position`].
    pub fn mean_position(&mut self) -> Result<f64> {
        #[cfg(feature = "cuda")]
        if self.use_gpu_for_observables()? {
            return self.mean_position_gpu();
        }
        Ok(self.mean_position_cpu())
    }

    /// Returns the mean momentum defined by [`Observables1D2C::mean_momentum`].
    pub fn mean_momentum(&mut self) -> Result<f64> {
        #[cfg(feature = "cuda")]
        if self.use_gpu_for_observables()? {
            return self.mean_momentum_gpu();
        }
        Ok(self.mean_momentum_cpu())
    }
}
