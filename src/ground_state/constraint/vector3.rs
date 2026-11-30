use crate::condensate::Condensate;
use crate::error::{Result, SupergrossError};
use crate::system::System;
use crate::validation::positive_finite;

#[derive(Debug, Clone, Copy)]
pub struct Constraint3D {
    pub target: (Option<f64>, Option<f64>, Option<f64>),
    pub tolerance: Option<f64>,
    pub penalty_strength: f64,
    pub multiplier_rate: f64,
}

pub struct ConstraintVector3 {
    config: Constraint3D,
    pub(super) effective_multiplier: (f64, f64, f64),
    lagrange_multiplier: (f64, f64, f64),
    last_update: f64,
}

impl ConstraintVector3 {
    pub(super) fn new(config: Constraint3D, time: f64) -> Self {
        Self {
            config,
            effective_multiplier: (0.0, 0.0, 0.0),
            lagrange_multiplier: (0.0, 0.0, 0.0),
            last_update: time,
        }
    }

    pub(crate) fn reset(&mut self, time: f64) {
        *self = Self::new(self.config, time);
    }

    pub(crate) fn update(
        &mut self,
        value: (f64, f64, f64),
        time: f64,
    ) -> (f64, f64, f64) {
        let rate = self.config.multiplier_rate * (time - self.last_update);
        for (target, value, lagrange, effective) in [
            (
                self.config.target.0,
                value.0,
                &mut self.lagrange_multiplier.0,
                &mut self.effective_multiplier.0,
            ),
            (
                self.config.target.1,
                value.1,
                &mut self.lagrange_multiplier.1,
                &mut self.effective_multiplier.1,
            ),
            (
                self.config.target.2,
                value.2,
                &mut self.lagrange_multiplier.2,
                &mut self.effective_multiplier.2,
            ),
        ] {
            if let Some(target) = target {
                let error = target - value;
                *lagrange += rate * error;
                *effective = *lagrange + self.config.penalty_strength * error;
            } else {
                *lagrange = 0.0;
                *effective = 0.0;
            }
        }
        self.last_update = time;

        self.effective_multiplier
    }
}

impl Constraint3D {
    pub(super) fn validate(&self) -> Result<()> {
        if self.target == (None, None, None) {
            return Err(SupergrossError::InvalidArgument {
                name: "target",
                reason: "must constrain at least one component",
            });
        }

        if ![self.target.0, self.target.1, self.target.2]
            .into_iter()
            .flatten()
            .all(f64::is_finite)
        {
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
    S: System<GroundStateConstraint = ConstraintVector3>,
{
    pub(crate) fn update_vector_multiplier(
        &mut self,
        value: (f64, f64, f64),
    ) -> (f64, f64, f64) {
        let constraint = self.ground_state_constraint.as_mut().unwrap();
        constraint.update(value, self.imaginary_time)
    }

    pub(crate) fn vector_constraint_convergence_enabled(&self) -> bool {
        self.ground_state_constraint
            .as_ref()
            .is_some_and(|constraint| constraint.config.tolerance.is_some())
    }

    pub(crate) fn vector_constraint_satisfied(
        &self,
        value: Option<(f64, f64, f64)>,
    ) -> bool {
        self.ground_state_constraint
            .as_ref()
            .is_none_or(|constraint| {
                constraint.config.tolerance.is_none_or(|tolerance| {
                    value.is_some_and(|value| {
                        [
                            (constraint.config.target.0, value.0),
                            (constraint.config.target.1, value.1),
                            (constraint.config.target.2, value.2),
                        ]
                        .into_iter()
                        .filter_map(|(target, value)| {
                            target.map(|target| value - target)
                        })
                        .fold(0.0, f64::hypot)
                            < tolerance
                    })
                })
            })
    }
}
