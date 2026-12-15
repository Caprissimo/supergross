use std::fmt;

use super::display::{DisplayColumns, Value};

use crate::condensate::Condensate;
use crate::error::Result;
use crate::system::System1D1C;

#[derive(Debug, Clone, Copy)]
#[non_exhaustive]
/// Observables for a one-dimensional, single-component condensate.
///
/// Time-dependent quantities are evaluated at the time
/// passed to [`Condensate1D1C::observables()`](crate::Condensate1D1C::observables).
pub struct Observables1D1C {
    /// Kinetic energy:
    ///
    /// $$
    /// E_{\mathrm{kin}} = \int dx\\,\psi^*(x)\left(-\frac{\partial_x^2}{2m}\right)\psi(x).
    /// $$
    pub kinetic_energy: f64,
    /// Trap energy:
    ///
    /// $$
    /// E_{\mathrm{trap}}(t) = \int dx\\,V_{\mathrm{trap}}(x,t)|\psi(x)|^2,
    /// $$
    ///
    /// where the trap potential $V_{\mathrm{trap}}$ is set by
    /// [`set_trap()`](crate::Condensate1D1C::set_trap).
    pub trap_energy: f64,
    /// Interaction energy:
    ///
    /// $$
    /// E_{\mathrm{int}}(t) = \int dx\\,\mathcal{E}_{\mathrm{int}}(|\psi(x)|^2,t),
    /// $$
    ///
    /// where the energy density $\mathcal{E}_{\mathrm{int}}$ is set by
    /// [`set_interaction_energy_density()`](crate::Condensate1D1C::set_interaction_energy_density).
    pub interaction_energy: f64,
    /// Total energy:
    ///
    /// $$
    /// E_{\mathrm{tot}}(t) = E_{\mathrm{kin}} + E_{\mathrm{trap}}(t) + E_{\mathrm{int}}(t),
    /// $$
    ///
    /// where the terms are defined by
    /// [`kinetic_energy`](Observables1D1C::kinetic_energy),
    /// [`trap_energy`](Observables1D1C::trap_energy), and
    /// [`interaction_energy`](Observables1D1C::interaction_energy).
    pub total_energy: f64,
    /// Total energy in the moving frame:
    ///
    /// $$
    /// E_{\mathrm{tot}}^{\mathrm{mov}}(t) = E_{\mathrm{tot}}(t) - v(t)\int dx\\,\psi^*(x)(-i\partial_x)\psi(x),
    /// $$
    ///
    /// where $E_{\mathrm{tot}}(t)$ is defined by
    /// [`total_energy`](Observables1D1C::total_energy) and the velocity $v(t)$
    /// is set by
    /// [`set_moving_frame()`](crate::Condensate1D1C::set_moving_frame).
    /// Returns `None` if no moving frame is set.
    pub total_energy_moving: Option<f64>,
    /// Chemical potential $\mu$:
    ///
    /// $$
    /// N\mu(t) = E_{\mathrm{kin}} + E_{\mathrm{trap}}(t) + \int dx\\,V_{\mathrm{int}}(|\psi(x)|^2,t)|\psi(x)|^2 - v(t)\int dx\\,\psi^*(x)(-i\partial_x)\psi(x),
    /// $$
    ///
    /// where $N = \int dx\\,|\psi(x)|^2$.
    /// The energies $E_{\mathrm{kin}}$ and $E_{\mathrm{trap}}(t)$ are defined by
    /// [`kinetic_energy`](Observables1D1C::kinetic_energy) and
    /// [`trap_energy`](Observables1D1C::trap_energy), respectively.
    /// The interaction potential $V_{\mathrm{int}}$ is set by
    /// [`set_interaction_gp()`](crate::Condensate1D1C::set_interaction_gp).
    /// The velocity $v(t)$ is set by
    /// [`set_moving_frame()`](crate::Condensate1D1C::set_moving_frame), and is
    /// zero if no moving frame is set.
    pub chemical_potential: f64,
    /// Chemical potential with $v(t) = v_{\mathrm{eff}}$ in
    /// [`chemical_potential`](Observables1D1C::chemical_potential), where
    /// $v_{\mathrm{eff}}$ is the current effective velocity used by the
    /// ground-state momentum constraint, which is returned by
    /// [`ground_state_effective_velocity()`](crate::Condensate1D1C::ground_state_effective_velocity).
    /// Returns `None` if no ground-state momentum constraint is set.
    pub chemical_potential_constraint: Option<f64>,
    /// Mean position:
    ///
    /// $$
    /// \langle x\rangle = \frac{1}{N}\int dx\\,x|\psi(x)|^2,
    /// $$
    ///
    /// where $N = \int dx\\,|\psi(x)|^2$.
    pub position: f64,
    /// Mean squared position:
    ///
    /// $$
    /// \langle x^2\rangle = \frac{1}{N}\int dx\\,x^2|\psi(x)|^2,
    /// $$
    ///
    /// where $N = \int dx\\,|\psi(x)|^2$.
    pub position_sqr: f64,
    /// Mean momentum:
    ///
    /// $$
    /// \langle p\rangle = \frac{1}{N}\int dx\\,\psi^*(x)(-i\partial_x)\psi(x),
    /// $$
    ///
    /// where $N = \int dx\\,|\psi(x)|^2$.
    pub momentum: f64,
    /// Mean squared momentum:
    ///
    /// $$
    /// \langle p^2\rangle = \frac{1}{N}\int dx\\,\psi^*(x)(-\partial_x^2)\psi(x),
    /// $$
    ///
    /// where $N = \int dx\\,|\psi(x)|^2$.
    pub momentum_sqr: f64,
    /// Squared norm:
    ///
    /// $$
    /// N = \int dx\\,|\psi(x)|^2.
    /// $$
    pub norm_sqr: f64,
    /// Relative Gross-Pitaevskii residual:
    ///
    /// $$
    /// r(t) = \frac{\lVert H(t)\psi - \mu(t)\psi\rVert}{\lVert H(t)\psi\rVert},
    /// $$
    ///
    /// where $H(t)$ is the Gross-Pitaevskii operator for this system, including
    /// the moving-frame term if set, and $\mu(t)$ is defined by
    /// [`chemical_potential`](Observables1D1C::chemical_potential).
    /// Returns zero if $\lVert H(t)\psi\rVert$ is zero.
    pub residual: f64,
    /// Relative residual with $v(t) = v_{\mathrm{eff}}$ in
    /// [`residual`](Observables1D1C::residual), where $v_{\mathrm{eff}}$ is the
    /// current effective velocity used by the ground-state momentum constraint,
    /// which is returned by
    /// [`ground_state_effective_velocity()`](crate::Condensate1D1C::ground_state_effective_velocity).
    /// Returns `None` if no ground-state momentum constraint is set.
    pub residual_constraint: Option<f64>,
}

impl fmt::Display for Observables1D1C {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let entries = [
            ("Kinetic energy:", Value::Scalar(self.kinetic_energy)),
            ("Trap energy:", Value::Scalar(self.trap_energy)),
            (
                "Interaction energy:",
                Value::Scalar(self.interaction_energy),
            ),
            ("Total energy:", Value::Scalar(self.total_energy)),
            (
                "Total energy moving:",
                Value::OptionalScalar(self.total_energy_moving),
            ),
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
        ];
        DisplayColumns::new(f, &[&entries]).write_entries(f, &entries)
    }
}

impl Condensate<System1D1C> {
    /// Computes all [`Observables1D1C`] for the current order parameter at
    /// `time`.
    ///
    /// The specified time is used to evaluate time-dependent quantities.
    pub fn observables(&mut self, time: f64) -> Result<Observables1D1C> {
        #[cfg(feature = "cuda")]
        if self.use_gpu_for_observables()? {
            return self.observables_gpu(time);
        }
        self.observables_cpu(time)
    }

    /// Returns the kinetic energy defined by
    /// [`Observables1D1C::kinetic_energy`].
    pub fn kinetic_energy(&mut self) -> Result<f64> {
        #[cfg(feature = "cuda")]
        if self.use_gpu_for_observables()? {
            return self.kinetic_energy_gpu();
        }
        Ok(self.kinetic_energy_cpu())
    }

    /// Returns the trap energy defined by [`Observables1D1C::trap_energy`]
    /// at `time`.
    pub fn trap_energy(&mut self, time: f64) -> Result<f64> {
        #[cfg(feature = "cuda")]
        if self.use_gpu_for_observables()? {
            return self.trap_energy_gpu(time);
        }
        Ok(self.trap_energy_cpu(time))
    }

    /// Returns the interaction energy defined by
    /// [`Observables1D1C::interaction_energy`] at `time`.
    pub fn interaction_energy(&mut self, time: f64) -> Result<f64> {
        #[cfg(feature = "cuda")]
        if self.use_gpu_for_observables()? {
            return self.interaction_energy_gpu(time);
        }
        Ok(self.interaction_energy_cpu(time))
    }

    /// Returns the total energy defined by [`Observables1D1C::total_energy`]
    /// at `time`.
    pub fn total_energy(&mut self, time: f64) -> Result<f64> {
        #[cfg(feature = "cuda")]
        if self.use_gpu_for_observables()? {
            return self.total_energy_gpu(time);
        }
        Ok(self.total_energy_cpu(time))
    }

    /// Returns the total energy in the moving frame defined by
    /// [`Observables1D1C::total_energy_moving`] at `time`.
    pub fn total_energy_moving(&mut self, time: f64) -> Result<Option<f64>> {
        #[cfg(feature = "cuda")]
        if self.use_gpu_for_observables()? {
            return self.total_energy_moving_gpu(time);
        }
        Ok(self.total_energy_moving_cpu(time))
    }

    /// Returns the chemical potential defined by
    /// [`Observables1D1C::chemical_potential`] at `time`.
    pub fn chemical_potential(&mut self, time: f64) -> Result<f64> {
        #[cfg(feature = "cuda")]
        if self.use_gpu_for_observables()? {
            return self.chemical_potential_gpu(time);
        }
        Ok(self.chemical_potential_cpu(time))
    }

    /// Returns the constrained chemical potential defined by
    /// [`Observables1D1C::chemical_potential_constraint`] at `time`.
    pub fn chemical_potential_constraint(
        &mut self,
        time: f64,
    ) -> Result<Option<f64>> {
        #[cfg(feature = "cuda")]
        if self.use_gpu_for_observables()? {
            return self.chemical_potential_constraint_gpu(time);
        }
        Ok(self.chemical_potential_constraint_cpu(time))
    }

    /// Returns the mean position defined by [`Observables1D1C::position`].
    pub fn position(&mut self) -> Result<f64> {
        #[cfg(feature = "cuda")]
        if self.use_gpu_for_observables()? {
            return self.position_gpu();
        }
        Ok(self.position_cpu())
    }

    /// Returns the mean squared position defined by
    /// [`Observables1D1C::position_sqr`].
    pub fn position_sqr(&mut self) -> Result<f64> {
        #[cfg(feature = "cuda")]
        if self.use_gpu_for_observables()? {
            return self.position_sqr_gpu();
        }
        Ok(self.position_sqr_cpu())
    }

    /// Returns the mean momentum defined by [`Observables1D1C::momentum`].
    pub fn momentum(&mut self) -> Result<f64> {
        #[cfg(feature = "cuda")]
        if self.use_gpu_for_observables()? {
            return self.momentum_gpu();
        }
        Ok(self.momentum_cpu())
    }

    /// Returns the mean squared momentum defined by
    /// [`Observables1D1C::momentum_sqr`].
    pub fn momentum_sqr(&mut self) -> Result<f64> {
        #[cfg(feature = "cuda")]
        if self.use_gpu_for_observables()? {
            return self.momentum_sqr_gpu();
        }
        Ok(self.momentum_sqr_cpu())
    }

    /// Returns the squared norm defined by [`Observables1D1C::norm_sqr`].
    pub fn norm_sqr(&mut self) -> Result<f64> {
        #[cfg(feature = "cuda")]
        if self.use_gpu_for_observables()? {
            return self.norm_sqr_gpu();
        }
        Ok(self.norm_sqr_cpu())
    }

    /// Returns the relative residual defined by [`Observables1D1C::residual`]
    /// at `time`.
    pub fn residual(&mut self, time: f64) -> Result<f64> {
        let velocity = self
            .frame
            .as_ref()
            .map_or(0.0, |frame| (frame.velocity)(time));
        #[cfg(feature = "cuda")]
        if self.use_gpu_for_observables()? {
            return self.residual_gpu(time, velocity);
        }
        self.residual_cpu(time, velocity)
    }

    /// Returns the constrained relative residual defined by
    /// [`Observables1D1C::residual_constraint`] at `time`.
    pub fn residual_constraint(&mut self, time: f64) -> Result<Option<f64>> {
        #[cfg(feature = "cuda")]
        if self.use_gpu_for_observables()? {
            return self.residual_constraint_gpu(time);
        }
        self.residual_constraint_cpu(time)
    }
}
