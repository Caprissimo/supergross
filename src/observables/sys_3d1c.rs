use std::fmt;

use super::display::{DisplayColumns, Value};

use crate::condensate::Condensate;
use crate::error::Result;
use crate::system::System3D1C;

#[derive(Debug, Clone, Copy)]
#[non_exhaustive]
/// Observables for a three-dimensional, single-component condensate.
///
/// Time-dependent quantities are evaluated at the time
/// passed to [`Condensate3D1C::observables()`](crate::Condensate3D1C::observables).
pub struct Observables3D1C {
    /// Kinetic energy:
    ///
    /// $$
    /// E_{\mathrm{kin}} = \int d\mathbf{r}\\,\psi^*(\mathbf{r})\left(-\frac{\nabla^2}{2m}\right)\psi(\mathbf{r}).
    /// $$
    pub kinetic_energy: f64,
    /// Trap energy:
    ///
    /// $$
    /// E_{\mathrm{trap}}(t) = \int d\mathbf{r}\\,V_{\mathrm{trap}}(\mathbf{r},t)|\psi(\mathbf{r})|^2,
    /// $$
    ///
    /// where the trap potential $V_{\mathrm{trap}}$ is set by
    /// [`set_trap()`](crate::Condensate3D1C::set_trap).
    pub trap_energy: f64,
    /// Interaction energy:
    ///
    /// $$
    /// E_{\mathrm{int}}(t) = \int d\mathbf{r}\\,\mathcal{E}_{\mathrm{int}}(|\psi(\mathbf{r})|^2,t),
    /// $$
    ///
    /// where the energy density $\mathcal{E}_{\mathrm{int}}$ is set by
    /// [`set_interaction_energy_density()`](crate::Condensate3D1C::set_interaction_energy_density).
    pub interaction_energy: f64,
    /// Dipolar interaction energy:
    ///
    /// $$
    /// E_{\mathrm{dd}}(t) = \frac{1}{2}\int d\mathbf{r}\\,V_{\mathrm{dd}}(\mathbf{r},t)|\psi(\mathbf{r})|^2,
    /// $$
    ///
    /// where the dipolar potential $V_{\mathrm{dd}}$ is set by
    /// [`set_interaction_dipolar()`](crate::Condensate3D1C::set_interaction_dipolar).
    /// Returns `None` if no dipolar interaction is set.
    pub dipolar_energy: Option<f64>,
    /// Total energy:
    ///
    /// $$
    /// E_{\mathrm{tot}}(t) = E_{\mathrm{kin}} + E_{\mathrm{trap}}(t) + E_{\mathrm{int}}(t) + E_{\mathrm{dd}}(t),
    /// $$
    ///
    /// where the terms are defined by
    /// [`kinetic_energy`](Observables3D1C::kinetic_energy),
    /// [`trap_energy`](Observables3D1C::trap_energy),
    /// [`interaction_energy`](Observables3D1C::interaction_energy), and
    /// [`dipolar_energy`](Observables3D1C::dipolar_energy).
    /// The dipolar term is zero if no dipolar interaction is set.
    pub total_energy: f64,
    /// Total energy in the rotating frame:
    ///
    /// $$
    /// E_{\mathrm{tot}}^{\mathrm{rot}}(t) = E_{\mathrm{tot}}(t) - \boldsymbol{\Omega}(t)\cdot\int d\mathbf{r}\\,\psi^*(\mathbf{r})\mathbf{L}\psi(\mathbf{r}),
    /// $$
    ///
    /// where $E_{\mathrm{tot}}(t)$ is defined by
    /// [`total_energy`](Observables3D1C::total_energy),
    /// $\mathbf{L} = -i\mathbf{r}\times\nabla$ is the angular momentum operator,
    /// and the angular velocity $\boldsymbol{\Omega}(t)$ is set by
    /// [`set_rotating_frame()`](crate::Condensate3D1C::set_rotating_frame).
    /// Returns `None` if no rotating frame is set.
    pub total_energy_rotating: Option<f64>,
    /// Chemical potential $\mu$:
    ///
    /// $$
    /// N\mu(t) = E_{\mathrm{kin}} + E_{\mathrm{trap}}(t) + \int d\mathbf{r}\\,V_{\mathrm{int}}(|\psi(\mathbf{r})|^2,t)|\psi(\mathbf{r})|^2 + 2E_{\mathrm{dd}}(t) - \boldsymbol{\Omega}(t)\cdot\int d\mathbf{r}\\,\psi^*(\mathbf{r})\mathbf{L}\psi(\mathbf{r}),
    /// $$
    ///
    /// where $N = \int d\mathbf{r}\\,|\psi(\mathbf{r})|^2$.
    /// The energies $E_{\mathrm{kin}}$, $E_{\mathrm{trap}}(t)$, and
    /// $E_{\mathrm{dd}}(t)$ are defined by
    /// [`kinetic_energy`](Observables3D1C::kinetic_energy),
    /// [`trap_energy`](Observables3D1C::trap_energy), and
    /// [`dipolar_energy`](Observables3D1C::dipolar_energy), respectively.
    /// The dipolar term is zero if no dipolar interaction is set.
    /// The interaction potential $V_{\mathrm{int}}$ is set by
    /// [`set_interaction_gp()`](crate::Condensate3D1C::set_interaction_gp).
    /// The angular momentum operator is $\mathbf{L} = -i\mathbf{r}\times\nabla$.
    /// The angular velocity $\boldsymbol{\Omega}(t)$ is set by
    /// [`set_rotating_frame()`](crate::Condensate3D1C::set_rotating_frame), and
    /// is zero if no rotating frame is set.
    pub chemical_potential: f64,
    /// Chemical potential with
    /// $\boldsymbol{\Omega}(t) = \boldsymbol{\Omega}\_{\mathrm{eff}}$ in
    /// [`chemical_potential`](Observables3D1C::chemical_potential), where
    /// $\boldsymbol{\Omega}\_{\mathrm{eff}}$ is the current effective angular
    /// velocity used by the ground-state angular momentum constraint, which is
    /// returned by
    /// [`ground_state_effective_omega()`](crate::Condensate3D1C::ground_state_effective_omega).
    /// Returns `None` if no ground-state angular momentum constraint is set.
    pub chemical_potential_constraint: Option<f64>,
    /// Mean angular momentum along each axis,
    /// $(\langle L_x\rangle,\langle L_y\rangle,\langle L_z\rangle)$:
    ///
    /// $$
    /// \langle\mathbf{L}\rangle = \frac{1}{N}\int d\mathbf{r}\\,\psi^*(\mathbf{r})\mathbf{L}\psi(\mathbf{r}),
    /// $$
    ///
    /// where $\mathbf{L} = -i\mathbf{r}\times\nabla$ and
    /// $N = \int d\mathbf{r}\\,|\psi(\mathbf{r})|^2$.
    pub angular_momentum_axes: (f64, f64, f64),
    /// Mean position along each axis,
    /// $(\langle x\rangle,\langle y\rangle,\langle z\rangle)$:
    ///
    /// $$
    /// \langle q\rangle = \frac{1}{N}\int d\mathbf{r}\\,q|\psi(\mathbf{r})|^2, \qquad q \in \\{x,y,z\\},
    /// $$
    ///
    /// where $N = \int d\mathbf{r}\\,|\psi(\mathbf{r})|^2$.
    pub position_axes: (f64, f64, f64),
    /// Mean squared position along each axis,
    /// $(\langle x^2\rangle,\langle y^2\rangle,\langle z^2\rangle)$:
    ///
    /// $$
    /// \langle q^2\rangle = \frac{1}{N}\int d\mathbf{r}\\,q^2|\psi(\mathbf{r})|^2, \qquad q \in \\{x,y,z\\},
    /// $$
    ///
    /// where $N = \int d\mathbf{r}\\,|\psi(\mathbf{r})|^2$.
    pub position_sqr_axes: (f64, f64, f64),
    /// Mean squared distance from the origin:
    ///
    /// $$
    /// \langle r^2\rangle = \langle x^2\rangle + \langle y^2\rangle + \langle z^2\rangle,
    /// $$
    ///
    /// where the terms are defined by
    /// [`position_sqr_axes`](Observables3D1C::position_sqr_axes).
    pub position_sqr: f64,
    /// Mean momentum along each axis,
    /// $(\langle p_x\rangle,\langle p_y\rangle,\langle p_z\rangle)$:
    ///
    /// $$
    /// \langle p_q\rangle = \frac{1}{N}\int d\mathbf{r}\\,\psi^*(\mathbf{r})(-i\partial_q)\psi(\mathbf{r}), \qquad q \in \\{x,y,z\\},
    /// $$
    ///
    /// where $N = \int d\mathbf{r}\\,|\psi(\mathbf{r})|^2$.
    pub momentum_axes: (f64, f64, f64),
    /// Mean squared momentum along each axis,
    /// $(\langle p_x^2\rangle,\langle p_y^2\rangle,\langle p_z^2\rangle)$:
    ///
    /// $$
    /// \langle p_q^2\rangle = \frac{1}{N}\int d\mathbf{r}\\,\psi^*(\mathbf{r})(-\partial_q^2)\psi(\mathbf{r}), \qquad q \in \\{x,y,z\\},
    /// $$
    ///
    /// where $N = \int d\mathbf{r}\\,|\psi(\mathbf{r})|^2$.
    pub momentum_sqr_axes: (f64, f64, f64),
    /// Mean squared momentum:
    ///
    /// $$
    /// \langle p^2\rangle = \langle p_x^2\rangle + \langle p_y^2\rangle + \langle p_z^2\rangle,
    /// $$
    ///
    /// where the terms are defined by
    /// [`momentum_sqr_axes`](Observables3D1C::momentum_sqr_axes).
    pub momentum_sqr: f64,
    /// Squared norm:
    ///
    /// $$
    /// N = \int d\mathbf{r}\\,|\psi(\mathbf{r})|^2.
    /// $$
    pub norm_sqr: f64,
    /// Relative Gross–Pitaevskii residual:
    ///
    /// $$
    /// r(t) = \frac{\lVert H(t)\psi - \mu(t)\psi\rVert}{\lVert H(t)\psi\rVert},
    /// $$
    ///
    /// where $H(t)$ is the Gross–Pitaevskii operator for this system,
    /// including the dipolar interaction and rotating-frame term if set, and
    /// $\mu(t)$ is defined by
    /// [`chemical_potential`](Observables3D1C::chemical_potential).
    /// Returns zero if $\lVert H(t)\psi\rVert$ is zero.
    pub residual: f64,
    /// Relative residual with
    /// $\boldsymbol{\Omega}(t) = \boldsymbol{\Omega}\_{\mathrm{eff}}$ in
    /// [`residual`](Observables3D1C::residual), where
    /// $\boldsymbol{\Omega}\_{\mathrm{eff}}$ is the current effective angular
    /// velocity used by the ground-state angular momentum constraint, which is
    /// returned by
    /// [`ground_state_effective_omega()`](crate::Condensate3D1C::ground_state_effective_omega).
    /// Returns `None` if no ground-state angular momentum constraint is set.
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
    /// Computes all [`Observables3D1C`] for the current order parameter at
    /// `time`.
    ///
    /// The specified time is used to evaluate time-dependent quantities.
    pub fn observables(&mut self, time: f64) -> Result<Observables3D1C> {
        #[cfg(feature = "cuda")]
        if self.use_gpu_for_observables()? {
            return self.observables_gpu(time);
        }
        self.observables_cpu(time)
    }

    /// Returns the kinetic energy defined by
    /// [`Observables3D1C::kinetic_energy`].
    pub fn kinetic_energy(&mut self) -> Result<f64> {
        #[cfg(feature = "cuda")]
        if self.use_gpu_for_observables()? {
            return self.kinetic_energy_gpu();
        }
        Ok(self.kinetic_energy_cpu())
    }

    /// Returns the trap energy defined by [`Observables3D1C::trap_energy`]
    /// at `time`.
    pub fn trap_energy(&mut self, time: f64) -> Result<f64> {
        #[cfg(feature = "cuda")]
        if self.use_gpu_for_observables()? {
            return self.trap_energy_gpu(time);
        }
        Ok(self.trap_energy_cpu(time))
    }

    /// Returns the interaction energy defined by
    /// [`Observables3D1C::interaction_energy`] at `time`.
    pub fn interaction_energy(&mut self, time: f64) -> Result<f64> {
        #[cfg(feature = "cuda")]
        if self.use_gpu_for_observables()? {
            return self.interaction_energy_gpu(time);
        }
        Ok(self.interaction_energy_cpu(time))
    }

    /// Returns the dipolar interaction energy defined by
    /// [`Observables3D1C::dipolar_energy`] at `time`.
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

    /// Returns the total energy defined by [`Observables3D1C::total_energy`]
    /// at `time`.
    pub fn total_energy(&mut self, time: f64) -> Result<f64> {
        #[cfg(feature = "cuda")]
        if self.use_gpu_for_observables()? {
            return self.total_energy_gpu(time);
        }
        self.total_energy_cpu(time)
    }

    /// Returns the total energy in the rotating frame defined by
    /// [`Observables3D1C::total_energy_rotating`] at `time`.
    pub fn total_energy_rotating(&mut self, time: f64) -> Result<Option<f64>> {
        #[cfg(feature = "cuda")]
        if self.use_gpu_for_observables()? {
            return self.total_energy_rotating_gpu(time);
        }
        self.total_energy_rotating_cpu(time)
    }

    /// Returns the chemical potential defined by
    /// [`Observables3D1C::chemical_potential`] at `time`.
    pub fn chemical_potential(&mut self, time: f64) -> Result<f64> {
        #[cfg(feature = "cuda")]
        if self.use_gpu_for_observables()? {
            return self.chemical_potential_gpu(time);
        }
        self.chemical_potential_cpu(time)
    }

    /// Returns the constrained chemical potential defined by
    /// [`Observables3D1C::chemical_potential_constraint`] at `time`.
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

    /// Returns the mean angular momentum along each axis as defined by
    /// [`Observables3D1C::angular_momentum_axes`].
    pub fn angular_momentum_axes(&mut self) -> Result<(f64, f64, f64)> {
        #[cfg(feature = "cuda")]
        if self.use_gpu_for_observables()? {
            return self.angular_momentum_axes_gpu();
        }
        Ok(self.angular_momentum_axes_cpu())
    }

    /// Returns the mean position along each axis as defined by
    /// [`Observables3D1C::position_axes`].
    pub fn position_axes(&mut self) -> Result<(f64, f64, f64)> {
        #[cfg(feature = "cuda")]
        if self.use_gpu_for_observables()? {
            return self.position_axes_gpu();
        }
        Ok(self.position_axes_cpu())
    }

    /// Returns the mean squared position along each axis as defined by
    /// [`Observables3D1C::position_sqr_axes`].
    pub fn position_sqr_axes(&mut self) -> Result<(f64, f64, f64)> {
        #[cfg(feature = "cuda")]
        if self.use_gpu_for_observables()? {
            return self.position_sqr_axes_gpu();
        }
        Ok(self.position_sqr_axes_cpu())
    }

    /// Returns the mean squared distance from the origin defined by
    /// [`Observables3D1C::position_sqr`].
    pub fn position_sqr(&mut self) -> Result<f64> {
        #[cfg(feature = "cuda")]
        if self.use_gpu_for_observables()? {
            return self.position_sqr_gpu();
        }
        Ok(self.position_sqr_cpu())
    }

    /// Returns the mean momentum along each axis as defined by
    /// [`Observables3D1C::momentum_axes`].
    pub fn momentum_axes(&mut self) -> Result<(f64, f64, f64)> {
        #[cfg(feature = "cuda")]
        if self.use_gpu_for_observables()? {
            return self.momentum_axes_gpu();
        }
        Ok(self.momentum_axes_cpu())
    }

    /// Returns the mean squared momentum along each axis as defined by
    /// [`Observables3D1C::momentum_sqr_axes`].
    pub fn momentum_sqr_axes(&mut self) -> Result<(f64, f64, f64)> {
        #[cfg(feature = "cuda")]
        if self.use_gpu_for_observables()? {
            return self.momentum_sqr_axes_gpu();
        }
        Ok(self.momentum_sqr_axes_cpu())
    }

    /// Returns the mean squared momentum defined by
    /// [`Observables3D1C::momentum_sqr`].
    pub fn momentum_sqr(&mut self) -> Result<f64> {
        #[cfg(feature = "cuda")]
        if self.use_gpu_for_observables()? {
            return self.momentum_sqr_gpu();
        }
        Ok(self.momentum_sqr_cpu())
    }

    /// Returns the squared norm defined by [`Observables3D1C::norm_sqr`].
    pub fn norm_sqr(&mut self) -> Result<f64> {
        #[cfg(feature = "cuda")]
        if self.use_gpu_for_observables()? {
            return self.norm_sqr_gpu();
        }
        Ok(self.norm_sqr_cpu())
    }

    /// Returns the relative residual defined by [`Observables3D1C::residual`]
    /// at `time`.
    pub fn residual(&mut self, time: f64) -> Result<f64> {
        let omega = self.frame.as_ref().map(|frame| (frame.omega)(time));
        #[cfg(feature = "cuda")]
        if self.use_gpu_for_observables()? {
            return self.residual_gpu(time, omega);
        }
        self.residual_cpu(time, omega)
    }

    /// Returns the constrained relative residual defined by
    /// [`Observables3D1C::residual_constraint`] at `time`.
    pub fn residual_constraint(&mut self, time: f64) -> Result<Option<f64>> {
        #[cfg(feature = "cuda")]
        if self.use_gpu_for_observables()? {
            return self.residual_constraint_gpu(time);
        }
        self.residual_constraint_cpu(time)
    }
}
