use crate::condensate::Condensate;
use crate::error::{Result, SupergrossError};
use crate::system::System2D1C;
use crate::validation::positive_finite;

#[derive(Debug, Clone, Copy)]
pub struct AngularMomentumConstraint {
    pub target: f64,
    pub tolerance: Option<f64>,
    pub penalty_strength: f64,
    pub multiplier_rate: f64,
}

pub struct GroundStateConstraint2D1C {
    config: AngularMomentumConstraint,
    omega: f64,
    multiplier: f64,
    last_update: f64,
}

impl GroundStateConstraint2D1C {
    fn satisfied(&self, angular_momentum: f64) -> bool {
        self.config.tolerance.is_none_or(|tolerance| {
            (angular_momentum - self.config.target).abs() < tolerance
        })
    }

    pub(crate) fn reset(&mut self, time: f64) {
        self.omega = 0.0;
        self.multiplier = 0.0;
        self.last_update = time;
    }

    pub(crate) fn effective_omega(&self, angular_momentum: f64) -> f64 {
        self.multiplier
            + self.config.penalty_strength
                * (self.config.target - angular_momentum)
    }
}

impl Condensate<System2D1C> {
    // TODO: document incompatibility with frame
    pub fn set_ground_state_angular_momentum(
        &mut self,
        config: AngularMomentumConstraint,
    ) -> Result<()> {
        if !config.target.is_finite() {
            return Err(SupergrossError::InvalidArgument {
                name: "ground_state_angular_momentum",
                reason: "must be finite",
            });
        }

        if let Some(tolerance) = config.tolerance {
            positive_finite(
                "ground_state_angular_momentum_tolerance",
                tolerance,
            )?;
        }

        positive_finite("penalty_strength", config.penalty_strength)?;
        positive_finite("multiplier_rate", config.multiplier_rate)?;

        #[cfg(feature = "cuda")]
        self.gpu.kernels.ensure_rotation(&self.gpu.state.context)?;

        self.ground_state_constraint = Some(GroundStateConstraint2D1C {
            config,
            omega: 0.0,
            multiplier: 0.0,
            last_update: self.imaginary_time,
        });

        Ok(())
    }

    pub fn clear_ground_state_angular_momentum(&mut self) {
        self.ground_state_constraint = None;
    }

    // TODO: Explain significance (and chemical potential)
    pub fn ground_state_effective_omega(&self) -> Option<f64> {
        self.ground_state_constraint
            .as_ref()
            .map(|constraint| constraint.omega)
    }

    pub(crate) fn update_ground_state_omega(&mut self, angular_momentum: f64) {
        let constraint = self.ground_state_constraint.as_mut().unwrap();
        let elapsed = self.imaginary_time - constraint.last_update;
        constraint.multiplier += constraint.config.multiplier_rate
            * elapsed
            * (constraint.config.target - angular_momentum);
        constraint.last_update = self.imaginary_time;
        constraint.omega = constraint.effective_omega(angular_momentum);
    }

    pub(crate) fn angular_momentum_convergence_enabled(&self) -> bool {
        self.ground_state_constraint
            .as_ref()
            .is_some_and(|constraint| constraint.config.tolerance.is_some())
    }

    pub(crate) fn ground_state_angular_satisfied(
        &self,
        angular_momentum: f64,
        cycle_complete: bool,
    ) -> bool {
        self.ground_state_constraint
            .as_ref()
            .is_none_or(|constraint| {
                constraint.config.tolerance.is_none()
                    || (cycle_complete
                        && constraint.satisfied(angular_momentum))
            })
    }
}
