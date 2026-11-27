use crate::condensate::Condensate;
use crate::error::{Result, SupergrossError};
use crate::system::System;
use crate::validation::positive_finite;

#[derive(Debug, Clone, Copy)]
pub struct Constraint {
    pub target: f64,
    pub tolerance: Option<f64>,
    pub penalty_strength: f64,
    pub multiplier_rate: f64,
}

pub struct ConstraintScalar {
    config: Constraint,
    pub(super) effective_multiplier: f64,
    lagrange_multiplier: f64,
    last_update: f64,
}

impl ConstraintScalar {
    pub(super) fn new(config: Constraint, time: f64) -> Self {
        Self {
            config,
            effective_multiplier: 0.0,
            lagrange_multiplier: 0.0,
            last_update: time,
        }
    }

    pub(crate) fn reset(&mut self, time: f64) {
        *self = Self::new(self.config, time);
    }

    fn update(&mut self, value: f64, time: f64) -> f64 {
        let error = self.config.target - value;
        let elapsed = time - self.last_update;
        self.lagrange_multiplier +=
            self.config.multiplier_rate * elapsed * error;
        self.last_update = time;
        self.effective_multiplier =
            self.lagrange_multiplier + self.config.penalty_strength * error;
        self.effective_multiplier
    }
}

impl Constraint {
    pub(super) fn validate(&self) -> Result<()> {
        if !self.target.is_finite() {
            return Err(SupergrossError::InvalidArgument {
                name: "target",
                reason: "must be finite",
            });
        }

        if let Some(tolerance) = self.tolerance {
            positive_finite("tolerance", tolerance)?;
        }

        positive_finite("penalty_strength", self.penalty_strength)?;
        positive_finite("multiplier_rate", self.multiplier_rate)?;

        Ok(())
    }
}

impl<S> Condensate<S>
where
    S: System<GroundStateConstraint = ConstraintScalar>,
{
    pub(crate) fn update_ground_state_multiplier(&mut self, value: f64) -> f64 {
        let constraint = self.ground_state_constraint.as_mut().unwrap();
        constraint.update(value, self.imaginary_time)
    }

    pub(crate) fn constraint_convergence_enabled(&self) -> bool {
        self.ground_state_constraint
            .as_ref()
            .is_some_and(|constraint| constraint.config.tolerance.is_some())
    }

    pub(crate) fn ground_state_constraint_satisfied(
        &self,
        value: Option<f64>,
    ) -> bool {
        self.ground_state_constraint
            .as_ref()
            .is_none_or(|constraint| {
                constraint.config.tolerance.is_none_or(|tolerance| {
                    value.is_some_and(|value| {
                        (value - constraint.config.target).abs() < tolerance
                    })
                })
            })
    }
}
