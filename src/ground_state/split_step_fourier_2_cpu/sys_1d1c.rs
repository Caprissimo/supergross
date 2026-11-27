use ndarray::{Array1, Zip};
use ndrustfft::{ndfft_inplace_par, ndifft_inplace_par};

use crate::condensate::Condensate;
use crate::error::Result;
use crate::ground_state::{
    AdaptiveResidualConvergence, ConvergenceStatus, ResidualController,
    residual_satisfied,
};
use crate::operators::cpu::apply_position_step_1c;
use crate::system::System1D1C;

impl Condensate<System1D1C> {
    fn build_and_apply_position_step_ssf2cpu(&mut self, step: f64, time: f64) {
        let psi = &mut self.comps.c1.psi;
        let operator = &mut self.comps.workspace;
        let x = &self.grid.x.pos;
        let v_ext = &self.comps.c1.v_ext;
        let v_int = &self.comps.c1.v_int;

        Zip::from(psi).and(operator).and(x).par_for_each(
            |psi_i, operator_i, &x_i| {
                let v = v_ext(x_i, time) + v_int(psi_i.norm_sqr(), time);
                operator_i.re = (-step * v).exp();
                *psi_i *= operator_i.re;
            },
        );
    }

    fn apply_position_step_ssf2cpu(&mut self) {
        apply_position_step_1c(&mut self.comps.c1.psi, &self.comps.workspace);
    }

    fn apply_momentum_step_ssf2cpu(&mut self, operator: &Array1<f64>) {
        let psi = &mut self.comps.c1.psi;
        let fft = &self.grid.x.fft;

        ndfft_inplace_par(psi, fft, 0);

        Zip::from(psi.view_mut()).and(operator).par_for_each(
            |psi_i, &operator| {
                *psi_i *= operator;
            },
        );

        ndifft_inplace_par(psi, fft, 0);
    }

    pub(crate) fn ground_state_ssf2cpu(
        &mut self,
        mut dt: f64,
        max_iter: usize,
        convergence: Option<AdaptiveResidualConvergence>,
    ) -> Result<ConvergenceStatus> {
        #[cfg(feature = "cuda")]
        self.sync_cpu()?;
        #[cfg(feature = "cuda")]
        self.gpu.state.dirty_cpu();

        self.normalize_cpu()?;

        if let Some(constraint) = self.ground_state_constraint.as_mut() {
            constraint.reset(self.imaginary_time);
            let momentum = self.momentum_cpu();
            self.update_ground_state_multiplier(momentum);
        }

        let mut kinetic_operator = Array1::zeros(self.grid.x.mom.len());
        let mut operator_velocity = None;

        let mut residual_controller = convergence.map(ResidualController::new);
        let convergence_enabled =
            convergence.is_some() || self.constraint_convergence_enabled();
        let mut status = if convergence_enabled {
            ConvergenceStatus::NotConverged
        } else {
            ConvergenceStatus::NotChecked
        };

        if let Some(monitor) = self.ground_state_monitor.as_mut() {
            monitor.start_run();
            self.monitor_ground_state(0, max_iter, dt, |condensate| {
                Ok(condensate.observables_cpu(condensate.imaginary_time))
            })?;
        }

        for iter in 1..=max_iter {
            let midpoint = self.imaginary_time + 0.5 * dt;
            let velocity = self
                .frame
                .as_ref()
                .map(|frame| (frame.velocity)(midpoint))
                .or_else(|| self.ground_state_effective_velocity())
                .unwrap_or(0.0);
            if operator_velocity != Some(velocity) {
                self.build_kinetic_operator_cpu(
                    &mut kinetic_operator,
                    dt,
                    velocity,
                );

                operator_velocity = Some(velocity);
            }

            self.build_and_apply_position_step_ssf2cpu(0.5 * dt, midpoint);

            self.apply_momentum_step_ssf2cpu(&kinetic_operator);

            self.apply_position_step_ssf2cpu();

            self.normalize_cpu()?;

            self.imaginary_time += dt;

            let momentum = self.ground_state_constraint.is_some().then(|| {
                let momentum = self.momentum_cpu();
                self.update_ground_state_multiplier(momentum);
                momentum
            });

            self.monitor_ground_state(iter, max_iter, dt, |condensate| {
                Ok(condensate.observables_cpu(condensate.imaginary_time))
            })?;

            let residual_satisfied = residual_satisfied!(
                residual_controller, dt, iter == max_iter,
                cycle_complete: true,
                residual: {
                    let velocity = self
                        .frame
                        .as_ref()
                        .map(|frame| (frame.velocity)(self.imaginary_time))
                        .or_else(|| self.ground_state_effective_velocity())
                        .unwrap_or(0.0);
                    self.residual_cpu(self.imaginary_time, velocity)
                },
                rebuild: operator_velocity = None
            );

            if convergence_enabled
                && residual_satisfied
                && self.ground_state_constraint_satisfied(momentum)
            {
                status = ConvergenceStatus::Converged;
                break;
            }
        }

        Ok(status)
    }
}
