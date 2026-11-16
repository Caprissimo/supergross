const HISTORY_SIZE: usize = 32;
const STEP_REDUCTION_FACTOR: f64 = 0.5;
const MAX_RELATIVE_VARIATION: f64 = 1.0e-8;
const FLOOR_MARGIN: f64 = 1.25;

#[derive(Debug, Clone, Copy)]
pub struct ResidualConvergence {
    pub tolerance: f64,
    pub check_interval: f64,
    pub adaptive: bool,
}

pub(crate) enum ResidualDecision {
    Continue,
    Converged,
    ReduceStep { factor: f64 },
}

pub(crate) struct ResidualController {
    tolerance: f64,
    check_interval: f64,
    elapsed_since_check: f64,
    adaptive: bool,
    history: [f64; HISTORY_SIZE],
    history_len: usize,
    history_index: usize,
    estimated_floor: f64,
}

impl ResidualController {
    pub(crate) fn new(convergence: ResidualConvergence) -> Self {
        Self {
            tolerance: convergence.tolerance,
            check_interval: convergence.check_interval,
            elapsed_since_check: 0.0,
            adaptive: convergence.adaptive,
            history: [0.0; HISTORY_SIZE],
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

        if self.check_interval <= 0.0 {
            return true;
        }

        if self.elapsed_since_check < self.check_interval {
            return false;
        }

        self.elapsed_since_check %= self.check_interval;

        true
    }

    pub(crate) fn observe(&mut self, residual: f64) -> ResidualDecision {
        if residual <= self.tolerance {
            return ResidualDecision::Converged;
        }

        if !self.adaptive {
            return ResidualDecision::Continue;
        }

        self.history[self.history_index] = residual;
        self.history_index = (self.history_index + 1) % HISTORY_SIZE;
        self.history_len = (self.history_len + 1).min(HISTORY_SIZE);

        let plateau = if self.history_len == HISTORY_SIZE {
            let (min, max) = self
                .history
                .iter()
                .fold((residual, residual), |(min, max), &value| {
                    (min.min(value), max.max(value))
                });
            (max - min) / max < MAX_RELATIVE_VARIATION
        } else {
            false
        };

        let floor_reached = residual <= FLOOR_MARGIN * self.estimated_floor;
        if !plateau && !floor_reached {
            return ResidualDecision::Continue;
        }

        if plateau {
            self.estimated_floor = residual;
        }
        self.estimated_floor *= STEP_REDUCTION_FACTOR * STEP_REDUCTION_FACTOR;
        self.elapsed_since_check = 0.0;
        self.history_len = 0;
        self.history_index = 0;

        ResidualDecision::ReduceStep {
            factor: STEP_REDUCTION_FACTOR,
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
