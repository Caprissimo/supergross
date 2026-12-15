use std::fmt;

use super::display::{DisplayColumns, Value};

use crate::components::ComponentId;
use crate::condensate::Condensate;
use crate::error::Result;
use crate::system::System3D2C;

#[derive(Debug, Default, Clone, Copy)]
#[non_exhaustive]
/// Observables for one component of a three-dimensional, two-component condensate.
///
/// Here $j$ denotes the selected component. Time-dependent quantities are
/// evaluated at the time passed to
/// [`Condensate3D2C::observables()`](crate::Condensate3D2C::observables).
pub struct ComponentObservables3D {
    /// Kinetic energy:
    ///
    /// $$
    /// E_{\mathrm{kin},j} = \int d\mathbf{r}\\,\psi_j^*(\mathbf{r})\left(-\frac{\nabla^2}{2m_j}\right)\psi_j(\mathbf{r}).
    /// $$
    pub kinetic_energy: f64,
    /// Trap energy:
    ///
    /// $$
    /// E_{\mathrm{trap},j}(t) = \int d\mathbf{r}\\,V_{\mathrm{trap},j}(\mathbf{r},t)|\psi_j(\mathbf{r})|^2,
    /// $$
    ///
    /// where the trap potential $V_{\mathrm{trap},j}$ is set by
    /// [`set_trap()`](crate::Condensate3D2C::set_trap).
    pub trap_energy: f64,
    /// Chemical potential $\mu_j$:
    ///
    /// $$
    /// N_j\mu_j(t) = E_{\mathrm{kin},j} + E_{\mathrm{trap},j}(t) + \int d\mathbf{r}\\,V_{\mathrm{int},j}(n_1,n_2,t)n_j - N_j\boldsymbol{\Omega}(t)\cdot\langle\mathbf{L}\rangle_j,
    /// $$
    ///
    /// where $n_j = |\psi_j(\mathbf{r})|^2$, $N_j$ is defined by
    /// [`norm_sqr`](Self::norm_sqr), and the energies and mean angular momentum
    /// by [`kinetic_energy`](Self::kinetic_energy),
    /// [`trap_energy`](Self::trap_energy), and
    /// [`angular_momentum_axes`](Self::angular_momentum_axes).
    /// The interaction potential $V_{\mathrm{int},j}$ is set by
    /// [`set_interaction_gp()`](crate::Condensate3D2C::set_interaction_gp).
    /// The angular velocity $\boldsymbol{\Omega}(t)$ is set by
    /// [`set_rotating_frame()`](crate::Condensate3D2C::set_rotating_frame), and
    /// is zero if no rotating frame is set.
    pub chemical_potential: f64,
    /// Chemical potential with
    /// $\boldsymbol{\Omega}(t) = \boldsymbol{\Omega}\_{\mathrm{eff}}$ in
    /// [`chemical_potential`](Self::chemical_potential), where
    /// $\boldsymbol{\Omega}\_{\mathrm{eff}}$ is the current effective angular
    /// velocity used by the ground-state angular momentum constraint, which is
    /// returned by
    /// [`ground_state_effective_omega()`](crate::Condensate3D2C::ground_state_effective_omega).
    /// Returns `None` if no ground-state angular momentum constraint is set.
    pub chemical_potential_constraint: Option<f64>,
    /// Mean angular momentum along each axis,
    /// $(\langle L_x\rangle_j,\langle L_y\rangle_j,\langle L_z\rangle_j)$:
    ///
    /// $$
    /// \langle\mathbf{L}\rangle_j = \frac{1}{N_j}\int d\mathbf{r}\\,\psi_j^*(\mathbf{r})\mathbf{L}\psi_j(\mathbf{r}),
    /// $$
    ///
    /// where $\mathbf{L} = -i\mathbf{r}\times\nabla$ and $N_j$ is defined by
    /// [`norm_sqr`](Self::norm_sqr).
    pub angular_momentum_axes: (f64, f64, f64),
    /// Mean position along each axis,
    /// $(\langle x\rangle_j,\langle y\rangle_j,\langle z\rangle_j)$:
    ///
    /// $$
    /// \langle q\rangle_j = \frac{1}{N_j}\int d\mathbf{r}\\,q|\psi_j(\mathbf{r})|^2, \qquad q \in \\{x,y,z\\},
    /// $$
    ///
    /// where $N_j$ is defined by [`norm_sqr`](Self::norm_sqr).
    pub position_axes: (f64, f64, f64),
    /// Mean squared position along each axis,
    /// $(\langle x^2\rangle_j,\langle y^2\rangle_j,\langle z^2\rangle_j)$:
    ///
    /// $$
    /// \langle q^2\rangle_j = \frac{1}{N_j}\int d\mathbf{r}\\,q^2|\psi_j(\mathbf{r})|^2, \qquad q \in \\{x,y,z\\},
    /// $$
    ///
    /// where $N_j$ is defined by [`norm_sqr`](Self::norm_sqr).
    pub position_sqr_axes: (f64, f64, f64),
    /// Mean squared distance from the origin:
    ///
    /// $$
    /// \langle r^2\rangle_j = \langle x^2\rangle_j + \langle y^2\rangle_j + \langle z^2\rangle_j,
    /// $$
    ///
    /// where the terms are defined by
    /// [`position_sqr_axes`](Self::position_sqr_axes).
    pub position_sqr: f64,
    /// Mean momentum along each axis,
    /// $(\langle p_x\rangle_j,\langle p_y\rangle_j,\langle p_z\rangle_j)$:
    ///
    /// $$
    /// \langle p_q\rangle_j = \frac{1}{N_j}\int d\mathbf{r}\\,\psi_j^*(\mathbf{r})(-i\partial_q)\psi_j(\mathbf{r}), \qquad q \in \\{x,y,z\\},
    /// $$
    ///
    /// where $N_j$ is defined by [`norm_sqr`](Self::norm_sqr).
    pub momentum_axes: (f64, f64, f64),
    /// Mean squared momentum along each axis,
    /// $(\langle p_x^2\rangle_j,\langle p_y^2\rangle_j,\langle p_z^2\rangle_j)$:
    ///
    /// $$
    /// \langle p_q^2\rangle_j = \frac{1}{N_j}\int d\mathbf{r}\\,\psi_j^*(\mathbf{r})(-\partial_q^2)\psi_j(\mathbf{r}), \qquad q \in \\{x,y,z\\},
    /// $$
    ///
    /// where $N_j$ is defined by [`norm_sqr`](Self::norm_sqr).
    pub momentum_sqr_axes: (f64, f64, f64),
    /// Mean squared momentum:
    ///
    /// $$
    /// \langle p^2\rangle_j = \langle p_x^2\rangle_j + \langle p_y^2\rangle_j + \langle p_z^2\rangle_j,
    /// $$
    ///
    /// where the terms are defined by
    /// [`momentum_sqr_axes`](Self::momentum_sqr_axes).
    pub momentum_sqr: f64,
    /// Squared norm:
    ///
    /// $$
    /// N_j = \int d\mathbf{r}\\,|\psi_j(\mathbf{r})|^2.
    /// $$
    pub norm_sqr: f64,
    /// Relative Gross-Pitaevskii residual:
    ///
    /// $$
    /// r_j(t) = \frac{\lVert H_j(t)\psi_j - \mu_j(t)\psi_j\rVert}{\lVert H_j(t)\psi_j\rVert},
    /// $$
    ///
    /// where $H_j(t)$ is the Gross-Pitaevskii operator for this component,
    /// including the rotating-frame term if set, and $\mu_j(t)$ is defined by
    /// [`chemical_potential`](Self::chemical_potential).
    /// Returns zero if $\lVert H_j(t)\psi_j\rVert$ is zero.
    pub residual: f64,
    /// Relative residual with
    /// $\boldsymbol{\Omega}(t) = \boldsymbol{\Omega}\_{\mathrm{eff}}$ in
    /// [`residual`](Self::residual), where
    /// $\boldsymbol{\Omega}\_{\mathrm{eff}}$ is the current effective angular
    /// velocity used by the ground-state angular momentum constraint, which is
    /// returned by
    /// [`ground_state_effective_omega()`](crate::Condensate3D2C::ground_state_effective_omega).
    /// Returns `None` if no ground-state angular momentum constraint is set.
    pub residual_constraint: Option<f64>,
}

impl ComponentObservables3D {
    fn entries(&self) -> [(&'static str, Value); 14] {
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
        ]
    }
}

impl fmt::Display for ComponentObservables3D {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let entries = self.entries();
        DisplayColumns::new(f, &[&entries]).write_entries(f, &entries)
    }
}

#[derive(Debug, Default, Clone, Copy)]
#[non_exhaustive]
/// Observables for a three-dimensional, two-component condensate.
///
/// Time-dependent quantities are evaluated at the time passed to
/// [`Condensate3D2C::observables()`](crate::Condensate3D2C::observables).
pub struct Observables3D2C {
    /// Observables for the first component.
    pub component1: ComponentObservables3D,
    /// Observables for the second component.
    pub component2: ComponentObservables3D,
    /// Interaction energy:
    ///
    /// $$
    /// E_{\mathrm{int}}(t) = \int d\mathbf{r}\\,\mathcal{E}_{\mathrm{int}}(n_1,n_2,t),
    /// $$
    ///
    /// where $n_j = |\psi_j(\mathbf{r})|^2$ and the energy density
    /// $\mathcal{E}_{\mathrm{int}}$ is set by
    /// [`set_interaction_energy_density()`](crate::Condensate3D2C::set_interaction_energy_density).
    pub interaction_energy: f64,
    /// Total energy:
    ///
    /// $$
    /// E_{\mathrm{tot}}(t) = E_{\mathrm{kin},1} + E_{\mathrm{kin},2} + E_{\mathrm{trap},1}(t) + E_{\mathrm{trap},2}(t) + E_{\mathrm{int}}(t),
    /// $$
    ///
    /// where the component energies are defined by
    /// [`kinetic_energy`](ComponentObservables3D::kinetic_energy) and
    /// [`trap_energy`](ComponentObservables3D::trap_energy), and the shared
    /// interaction energy by [`interaction_energy`](Self::interaction_energy).
    pub total_energy: f64,
    /// Total energy in the rotating frame:
    ///
    /// $$
    /// E_{\mathrm{tot}}^{\mathrm{rot}}(t) = E_{\mathrm{tot}}(t) - \boldsymbol{\Omega}(t)\cdot\left(N_1\langle\mathbf{L}\rangle_1 + N_2\langle\mathbf{L}\rangle_2\right),
    /// $$
    ///
    /// where $E_{\mathrm{tot}}(t)$ is defined by
    /// [`total_energy`](Self::total_energy), $N_j$ by
    /// [`norm_sqr`](ComponentObservables3D::norm_sqr), and $\langle\mathbf{L}\rangle_j$
    /// by [`angular_momentum_axes`](ComponentObservables3D::angular_momentum_axes).
    /// The angular velocity $\boldsymbol{\Omega}(t)$ is set by
    /// [`set_rotating_frame()`](crate::Condensate3D2C::set_rotating_frame).
    /// Returns `None` if no rotating frame is set.
    pub total_energy_rotating: Option<f64>,
    /// Mean angular momentum across both components, in $(L_x, L_y, L_z)$ order:
    ///
    /// $$
    /// \langle\mathbf{L}\rangle = \frac{N_1\langle\mathbf{L}\rangle_1 + N_2\langle\mathbf{L}\rangle_2}{N_1 + N_2},
    /// $$
    ///
    /// where $\langle\mathbf{L}\rangle_j$ is defined by
    /// [`angular_momentum_axes`](ComponentObservables3D::angular_momentum_axes) and $N_j$ by
    /// [`norm_sqr`](ComponentObservables3D::norm_sqr).
    pub mean_angular_momentum_axes: (f64, f64, f64),
    /// Mean position across both components, in $(x, y, z)$ order:
    ///
    /// $$
    /// \langle\mathbf{r}\rangle = \frac{N_1\langle\mathbf{r}\rangle_1 + N_2\langle\mathbf{r}\rangle_2}{N_1 + N_2},
    /// $$
    ///
    /// where $\langle\mathbf{r}\rangle_j$ is defined by
    /// [`position_axes`](ComponentObservables3D::position_axes) and $N_j$ by
    /// [`norm_sqr`](ComponentObservables3D::norm_sqr).
    pub mean_position_axes: (f64, f64, f64),
    /// Mean momentum across both components, in $(p_x, p_y, p_z)$ order:
    ///
    /// $$
    /// \langle\mathbf{p}\rangle = \frac{N_1\langle\mathbf{p}\rangle_1 + N_2\langle\mathbf{p}\rangle_2}{N_1 + N_2},
    /// $$
    ///
    /// where $\langle\mathbf{p}\rangle_j$ is defined by
    /// [`momentum_axes`](ComponentObservables3D::momentum_axes) and $N_j$ by
    /// [`norm_sqr`](ComponentObservables3D::norm_sqr).
    pub mean_momentum_axes: (f64, f64, f64),
}

impl fmt::Display for Observables3D2C {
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
                "Total energy rotating:",
                Value::OptionalScalar(self.total_energy_rotating),
            ),
            (
                "Mean angular momentum axes:",
                Value::Triple(self.mean_angular_momentum_axes),
            ),
            (
                "Mean position axes:",
                Value::Triple(self.mean_position_axes),
            ),
            (
                "Mean momentum axes:",
                Value::Triple(self.mean_momentum_axes),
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

impl Condensate<System3D2C> {
    /// Computes all [`Observables3D2C`] for the current order parameters at
    /// `time`.
    ///
    /// The specified time is used to evaluate time-dependent quantities.
    pub fn observables(&mut self, time: f64) -> Result<Observables3D2C> {
        #[cfg(feature = "cuda")]
        if self.use_gpu_for_observables()? {
            return self.observables_gpu(time);
        }
        self.observables_cpu(time)
    }

    /// Returns the selected component's kinetic energy defined by
    /// [`ComponentObservables3D::kinetic_energy`].
    pub fn kinetic_energy(&mut self, component: ComponentId) -> Result<f64> {
        #[cfg(feature = "cuda")]
        if self.use_gpu_for_observables()? {
            return self.kinetic_energy_gpu(component);
        }
        Ok(self.kinetic_energy_cpu(component))
    }

    /// Returns the selected component's trap energy defined by
    /// [`ComponentObservables3D::trap_energy`] at `time`.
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
    /// [`ComponentObservables3D::chemical_potential`] at `time`.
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
    /// by [`ComponentObservables3D::chemical_potential_constraint`] at `time`.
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

    /// Returns the selected component's mean angular momentum along each axis
    /// as defined by [`ComponentObservables3D::angular_momentum_axes`].
    pub fn angular_momentum_axes(
        &mut self,
        component: ComponentId,
    ) -> Result<(f64, f64, f64)> {
        #[cfg(feature = "cuda")]
        if self.use_gpu_for_observables()? {
            return self.angular_momentum_axes_gpu(component);
        }
        Ok(self.angular_momentum_axes_cpu(component))
    }

    /// Returns the selected component's mean position along each axis as
    /// defined by [`ComponentObservables3D::position_axes`].
    pub fn position_axes(
        &mut self,
        component: ComponentId,
    ) -> Result<(f64, f64, f64)> {
        #[cfg(feature = "cuda")]
        if self.use_gpu_for_observables()? {
            return self.position_axes_gpu(component);
        }
        Ok(self.position_axes_cpu(component))
    }

    /// Returns the selected component's mean squared position along each axis
    /// as defined by [`ComponentObservables3D::position_sqr_axes`].
    pub fn position_sqr_axes(
        &mut self,
        component: ComponentId,
    ) -> Result<(f64, f64, f64)> {
        #[cfg(feature = "cuda")]
        if self.use_gpu_for_observables()? {
            return self.position_sqr_axes_gpu(component);
        }
        Ok(self.position_sqr_axes_cpu(component))
    }

    /// Returns the selected component's mean squared distance from the origin
    /// defined by [`ComponentObservables3D::position_sqr`].
    pub fn position_sqr(&mut self, component: ComponentId) -> Result<f64> {
        #[cfg(feature = "cuda")]
        if self.use_gpu_for_observables()? {
            return self.position_sqr_gpu(component);
        }
        Ok(self.position_sqr_cpu(component))
    }

    /// Returns the selected component's mean momentum along each axis as
    /// defined by [`ComponentObservables3D::momentum_axes`].
    pub fn momentum_axes(
        &mut self,
        component: ComponentId,
    ) -> Result<(f64, f64, f64)> {
        #[cfg(feature = "cuda")]
        if self.use_gpu_for_observables()? {
            return self.momentum_axes_gpu(component);
        }
        Ok(self.momentum_axes_cpu(component))
    }

    /// Returns the selected component's mean squared momentum along each axis
    /// as defined by [`ComponentObservables3D::momentum_sqr_axes`].
    pub fn momentum_sqr_axes(
        &mut self,
        component: ComponentId,
    ) -> Result<(f64, f64, f64)> {
        #[cfg(feature = "cuda")]
        if self.use_gpu_for_observables()? {
            return self.momentum_sqr_axes_gpu(component);
        }
        Ok(self.momentum_sqr_axes_cpu(component))
    }

    /// Returns the selected component's mean squared momentum defined by
    /// [`ComponentObservables3D::momentum_sqr`].
    pub fn momentum_sqr(&mut self, component: ComponentId) -> Result<f64> {
        #[cfg(feature = "cuda")]
        if self.use_gpu_for_observables()? {
            return self.momentum_sqr_gpu(component);
        }
        Ok(self.momentum_sqr_cpu(component))
    }

    /// Returns the selected component's squared norm defined by
    /// [`ComponentObservables3D::norm_sqr`].
    pub fn norm_sqr(&mut self, component: ComponentId) -> Result<f64> {
        #[cfg(feature = "cuda")]
        if self.use_gpu_for_observables()? {
            return self.norm_sqr_gpu(component);
        }
        Ok(self.norm_sqr_cpu(component))
    }

    /// Returns the selected component's relative residual defined by
    /// [`ComponentObservables3D::residual`] at `time`.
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
        self.residual_cpu(component, time, omega)
    }

    /// Returns the selected component's constrained relative residual defined
    /// by [`ComponentObservables3D::residual_constraint`] at `time`.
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
    /// [`Observables3D2C::interaction_energy`] at `time`.
    pub fn interaction_energy(&mut self, time: f64) -> Result<f64> {
        #[cfg(feature = "cuda")]
        if self.use_gpu_for_observables()? {
            return self.interaction_energy_gpu(time);
        }
        Ok(self.interaction_energy_cpu(time))
    }

    /// Returns the total energy defined by [`Observables3D2C::total_energy`]
    /// at `time`.
    pub fn total_energy(&mut self, time: f64) -> Result<f64> {
        #[cfg(feature = "cuda")]
        if self.use_gpu_for_observables()? {
            return self.total_energy_gpu(time);
        }
        Ok(self.total_energy_cpu(time))
    }

    /// Returns the total energy in the rotating frame defined by
    /// [`Observables3D2C::total_energy_rotating`] at `time`.
    pub fn total_energy_rotating(&mut self, time: f64) -> Result<Option<f64>> {
        #[cfg(feature = "cuda")]
        if self.use_gpu_for_observables()? {
            return self.total_energy_rotating_gpu(time);
        }
        Ok(self.total_energy_rotating_cpu(time))
    }

    /// Returns the mean angular momentum defined by
    /// [`Observables3D2C::mean_angular_momentum_axes`].
    pub fn mean_angular_momentum_axes(&mut self) -> Result<(f64, f64, f64)> {
        #[cfg(feature = "cuda")]
        if self.use_gpu_for_observables()? {
            return self.mean_angular_momentum_axes_gpu();
        }
        Ok(self.mean_angular_momentum_axes_cpu())
    }

    /// Returns the mean position defined by
    /// [`Observables3D2C::mean_position_axes`].
    pub fn mean_position_axes(&mut self) -> Result<(f64, f64, f64)> {
        #[cfg(feature = "cuda")]
        if self.use_gpu_for_observables()? {
            return self.mean_position_axes_gpu();
        }
        Ok(self.mean_position_axes_cpu())
    }

    /// Returns the mean momentum defined by
    /// [`Observables3D2C::mean_momentum_axes`].
    pub fn mean_momentum_axes(&mut self) -> Result<(f64, f64, f64)> {
        #[cfg(feature = "cuda")]
        if self.use_gpu_for_observables()? {
            return self.mean_momentum_axes_gpu();
        }
        Ok(self.mean_momentum_axes_cpu())
    }
}
