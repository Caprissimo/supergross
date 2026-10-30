const MIN_RELATIVE_IMPROVEMENT: f64 = 1.0e-3;
const STAGNANT_CHECKS: usize = 3;
const STEP_REDUCTION_FACTOR: f64 = 1.0e-1;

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
    previous_residual: Option<f64>,
    stagnant_checks: usize,
}

impl ResidualController {
    pub(crate) fn new(convergence: ResidualConvergence) -> Self {
        Self {
            tolerance: convergence.tolerance,
            check_interval: convergence.check_interval,
            elapsed_since_check: 0.0,
            adaptive: convergence.adaptive,
            previous_residual: None,
            stagnant_checks: 0,
        }
    }

    pub(crate) fn should_check(&mut self, step: f64) -> bool {
        if self.check_interval <= 0.0 {
            return true;
        }

        self.elapsed_since_check += step;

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

        let Some(previous_residual) = self.previous_residual.replace(residual)
        else {
            return ResidualDecision::Continue;
        };

        let relative_improvement =
            (previous_residual - residual) / previous_residual;

        if relative_improvement >= MIN_RELATIVE_IMPROVEMENT {
            self.stagnant_checks = 0;
            return ResidualDecision::Continue;
        }

        self.stagnant_checks += 1;

        if self.stagnant_checks < STAGNANT_CHECKS {
            return ResidualDecision::Continue;
        }

        self.elapsed_since_check = 0.0;
        self.previous_residual = None;
        self.stagnant_checks = 0;

        ResidualDecision::ReduceStep {
            factor: STEP_REDUCTION_FACTOR,
        }
    }
}

macro_rules! residual_converged {
    (
        $controller:expr, $dt:ident, $last:expr,
        residual: $residual:expr,
        rebuild: $rebuild:expr
    ) => {{
        use $crate::ground_state::convergence::ResidualDecision;

        let mut converged = false;

        if let Some(controller) = $controller.as_mut() {
            if controller.should_check($dt) || $last {
                match controller.observe($residual) {
                    ResidualDecision::Continue => {}
                    ResidualDecision::Converged => converged = true,
                    ResidualDecision::ReduceStep { factor } => {
                        $dt *= factor;
                        $rebuild;
                    }
                }
            }
        }

        converged
    }};
}

pub(crate) use residual_converged;
