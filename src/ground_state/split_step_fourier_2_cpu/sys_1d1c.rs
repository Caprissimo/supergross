use ndarray::parallel::prelude::*;
use ndarray::{Array1, Zip};
use ndrustfft::{ndfft_inplace_par, ndifft_inplace_par};

use crate::condensate::Condensate;
use crate::error::Result;
use crate::ground_state::{
    AdaptiveResidualConvergence, ConvergenceStatus, ResidualController,
    residual_satisfied,
};
use crate::numerics::MIN_PAR_LEN;
use crate::operators::cpu::apply_position_step_1c;
use crate::system::System1D1C;

impl Condensate<System1D1C> {
    fn build_and_apply_position_step_ssf2cpu(&mut self, step: f64, time: f64) {
        let psi = &mut self.comps.c1.psi;
        let op = &mut self.workspace.cpu1;
        let x = &self.grid.x.pos;
        let v_ext = &self.comps.c1.v_ext;
        let v_int = &self.comps.c1.v_int;

        Zip::from(psi)
            .and(op)
            .and(x)
            .into_par_iter()
            .with_min_len(MIN_PAR_LEN)
            .for_each(|(psi_i, op_i, &x_i)| {
                let v = v_ext(x_i, time) + v_int(psi_i.norm_sqr(), time);
                op_i.re = (-step * v).exp();
                *psi_i *= op_i.re;
            });
    }

    fn apply_position_step_ssf2cpu(&mut self) {
        apply_position_step_1c(&mut self.comps.c1.psi, &self.workspace.cpu1);
    }

    fn apply_momentum_step_ssf2cpu(&mut self, op: &Array1<f64>) {
        let psi = &mut self.comps.c1.psi;
        let fft = &self.grid.x.fft;

        ndfft_inplace_par(psi, fft, 0);

        Zip::from(psi.view_mut())
            .and(op)
            .into_par_iter()
            .with_min_len(MIN_PAR_LEN)
            .for_each(|(psi_i, &op)| {
                *psi_i *= op;
            });

        ndifft_inplace_par(psi, fft, 0);
    }

    pub(crate) fn ground_state_ssf2cpu(
        &mut self,
        mut dt: f64,
        max_iter: usize,
        convergence: Option<AdaptiveResidualConvergence>,
    ) -> Result<ConvergenceStatus> {
        #[cfg(feature = "cuda")]
        {
            self.sync_cpu()?;
            self.gpu.state.dirty_cpu();
        }

        self.normalize_cpu()?;

        if let Some(constraint) = self.ground_state_constraint.as_mut() {
            constraint.reset(self.imaginary_time);
            let momentum = self.momentum_cpu();
            self.update_scalar_multiplier(momentum);
        }

        let mut op = Array1::zeros(self.grid.x.mom.len());
        let mut op_velocity = None;

        let mut residual_controller = convergence.map(ResidualController::new);
        let convergence_enabled = convergence.is_some()
            || self.scalar_constraint_convergence_enabled();
        let mut status = if convergence_enabled {
            ConvergenceStatus::NotConverged
        } else {
            ConvergenceStatus::NotChecked
        };

        if let Some(monitor) = self.ground_state_monitor.as_mut() {
            monitor.start_run()?;
            self.monitor_ground_state(0, max_iter, dt, |condensate| {
                condensate.observables_cpu(condensate.imaginary_time)
            })?;
        }

        for iter in 1..=max_iter {
            #[cfg(feature = "cuda")]
            self.gpu.state.dirty_cpu();

            let midpoint = self.imaginary_time + 0.5 * dt;
            let velocity = self
                .frame
                .as_ref()
                .map(|frame| (frame.velocity)(midpoint))
                .or_else(|| self.ground_state_effective_velocity())
                .unwrap_or(0.0);
            if op_velocity != Some(velocity) {
                self.build_kinetic_operator_cpu(&mut op, dt, velocity);

                op_velocity = Some(velocity);
            }

            self.build_and_apply_position_step_ssf2cpu(0.5 * dt, midpoint);

            self.apply_momentum_step_ssf2cpu(&op);

            self.apply_position_step_ssf2cpu();

            self.normalize_cpu()?;

            self.imaginary_time += dt;

            let momentum = self.ground_state_constraint.is_some().then(|| {
                let momentum = self.momentum_cpu();
                self.update_scalar_multiplier(momentum);
                momentum
            });

            self.monitor_ground_state(iter, max_iter, dt, |condensate| {
                condensate.observables_cpu(condensate.imaginary_time)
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
                    self.residual_cpu(self.imaginary_time, velocity)?
                },
                rebuild: op_velocity = None
            );

            if convergence_enabled
                && residual_satisfied
                && self.scalar_constraint_satisfied(momentum)
            {
                status = ConvergenceStatus::Converged;
                break;
            }
        }

        Ok(status)
    }
}
