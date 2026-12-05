use crate::condensate::Condensate;
use crate::error::{Result, SuperGrossError};
use crate::system::System;
use crate::validation::positive_finite;

#[derive(Debug, Clone, Copy)]
/// Configures a scalar ground-state constraint.
///
/// A large difference between the current value and the target can produce an
/// effective velocity or angular velocity that destabilizes the computation.
/// Try lowering `penalty_strength` and/or `multiplier_rate` if this occurs,
/// since smaller values generally move the system toward the target more slowly.
pub struct ConstraintScalarConfig {
    /// Desired constraint value. Must be finite.
    pub target: f64,
    /// Optional absolute error threshold for convergence. Must be finite and
    /// positive when set. `None` disables this convergence check.
    pub tolerance: Option<f64>,
    /// Strength of the correction proportional to the current error. Must be
    /// finite and positive.
    pub penalty_strength: f64,
    /// Rate at which the accumulated multiplier responds to the error. Must be
    /// finite and positive.
    pub multiplier_rate: f64,
}

pub struct ConstraintScalar {
    config: ConstraintScalarConfig,
    pub(super) effective_multiplier: f64,
    lagrange_multiplier: f64,
    last_update: f64,
}

impl ConstraintScalar {
    pub(super) fn new(config: ConstraintScalarConfig, time: f64) -> Self {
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

impl ConstraintScalarConfig {
    pub(super) fn validate(&self) -> Result<()> {
        if !self.target.is_finite() {
            return Err(SuperGrossError::InvalidArgument {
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
    pub(crate) fn update_scalar_multiplier(&mut self, value: f64) -> f64 {
        let constraint = self.ground_state_constraint.as_mut().unwrap();
        constraint.update(value, self.imaginary_time)
    }

    pub(crate) fn scalar_constraint_convergence_enabled(&self) -> bool {
        self.ground_state_constraint
            .as_ref()
            .is_some_and(|constraint| constraint.config.tolerance.is_some())
    }

    pub(crate) fn scalar_constraint_satisfied(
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
