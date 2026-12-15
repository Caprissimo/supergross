#[derive(Debug, Clone, Copy)]
/// Settings for residual convergence checks and adaptive imaginary-time steps.
///
/// Each check applies the Gross-Pitaevskii operator and computes a residual,
/// adding work to the ground-state iteration. Less frequent checks reduce this
/// cost, but may delay convergence detection and step-size reductions.
pub struct AdaptiveResidualConvergence {
    /// Threshold for the relative Gross-Pitaevskii residual:
    ///
    /// $$
    /// r = \frac{\lVert H\psi - \mu\psi\rVert}{\lVert H\psi\rVert},
    /// \qquad
    /// \mu = \frac{\operatorname{Re}\langle\psi|H|\psi\rangle}
    /// {\langle\psi|\psi\rangle}.
    /// $$
    ///
    /// Here $H$ is the active Gross-Pitaevskii operator, including any
    /// frame or ground-state constraint. For two-component systems, the larger
    /// component residual is compared with this threshold. A zero denominator
    /// gives a residual of zero. The threshold must be finite and positive.
    pub tolerance: f64,
    /// Imaginary-time interval between checks. Must be finite and nonnegative.
    /// When `check_interval` is zero, the residual is checked after every
    /// complete iteration cycle. The final complete cycle is checked even if
    /// the interval has not elapsed.
    pub check_interval: f64,
    /// Number of recent residuals used to detect a plateau. Must be at least two.
    pub history_size: usize,
    /// Factor applied to the step size when reduction is needed. Must be between zero
    /// and one.
    pub step_reduction_factor: f64,
    /// Maximum relative spread of residuals to be beconsidered a plateau. Must be
    /// finite and positive.
    pub max_relative_variation: f64,
    /// Margin above the estimated residual floor that triggers step reduction.
    /// Must be finite and at least one.
    pub floor_margin: f64,
}

pub(crate) enum ResidualDecision {
    Continue,
    Converged,
    ReduceStep { factor: f64 },
}

pub(crate) struct ResidualController {
    config: AdaptiveResidualConvergence,
    elapsed_since_check: f64,
    history: Vec<f64>,
    history_len: usize,
    history_index: usize,
    estimated_floor: f64,
}

impl ResidualController {
    pub(crate) fn new(config: AdaptiveResidualConvergence) -> Self {
        Self {
            config,
            elapsed_since_check: 0.0,
            history: vec![0.0; config.history_size],
            history_len: 0,
            history_index: 0,
            estimated_floor: 0.0,
        }
    }

    pub(crate) fn should_check(
        &mut self,
        step: f64,
        cycle_complete: bool,
    ) -> bool {
        self.elapsed_since_check += step;

        if !cycle_complete {
            return false;
        }

        if self.config.check_interval <= 0.0 {
            return true;
        }

        if self.elapsed_since_check < self.config.check_interval {
            return false;
        }

        self.elapsed_since_check %= self.config.check_interval;

        true
    }

    pub(crate) fn observe(&mut self, residual: f64) -> ResidualDecision {
        if residual <= self.config.tolerance {
            return ResidualDecision::Converged;
        }

        self.history[self.history_index] = residual;
        self.history_index = (self.history_index + 1) % self.history.len();
        self.history_len = (self.history_len + 1).min(self.history.len());

        let plateau = if self.history_len == self.history.len() {
            let (min, max) = self
                .history
                .iter()
                .fold((residual, residual), |(min, max), &value| {
                    (min.min(value), max.max(value))
                });
            (max - min) / max < self.config.max_relative_variation
        } else {
            false
        };

        let floor_reached =
            residual <= self.config.floor_margin * self.estimated_floor;
        if !plateau && !floor_reached {
            return ResidualDecision::Continue;
        }

        if plateau {
            self.estimated_floor = residual;
        }
        self.estimated_floor *= self.config.step_reduction_factor.powi(2);
        self.elapsed_since_check = 0.0;
        self.history_len = 0;
        self.history_index = 0;

        ResidualDecision::ReduceStep {
            factor: self.config.step_reduction_factor,
        }
    }
}

macro_rules! residual_satisfied {
    (
        $controller:expr, $dt:ident, $last:expr,
        cycle_complete: $cycle_complete:expr,
        residual: $residual:expr,
        rebuild: $rebuild:expr
    ) => {{
        use $crate::ground_state::convergence::ResidualDecision;

        let mut satisfied = true;

        if let Some(controller) = $controller.as_mut() {
            satisfied = false;
            let cycle_complete = $cycle_complete;
            if controller.should_check($dt, cycle_complete)
                || (cycle_complete && $last)
            {
                match controller.observe($residual) {
                    ResidualDecision::Continue => {}
                    ResidualDecision::Converged => satisfied = true,
                    ResidualDecision::ReduceStep { factor } => {
                        $dt *= factor;
                        $rebuild;
                    }
                }
            }
        }

        satisfied
    }};
}

pub(crate) use residual_satisfied;
