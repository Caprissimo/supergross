use ndarray::{Array1, Zip};
use ndrustfft::{ndfft_inplace_par, ndifft_inplace_par};

use crate::condensate::Condensate;
use crate::error::Result;
use crate::ground_state::{
    ConvergenceStatus, ResidualController, ResidualConvergence,
    residual_satisfied,
};
use crate::operators::cpu::apply_position_step_1c;
use crate::system::System2D1C;

impl Condensate<System2D1C> {
    fn build_and_apply_position_step_ssf2cpu(&mut self, step: f64, time: f64) {
        let psi = &mut self.comps.c1.psi;
        let operator = &mut self.comps.workspace;
        let x = &self.grid.x.pos;
        let y = &self.grid.y.pos;
        let v_ext = &self.comps.c1.v_ext;
        let v_int = &self.comps.c1.v_int;

        Zip::indexed(psi).and(operator).par_for_each(
            |(i, j), psi_ij, operator_ij| {
                let v =
                    v_ext((x[i], y[j]), time) + v_int(psi_ij.norm_sqr(), time);
                operator_ij.re = (-step * v).exp();
                *psi_ij *= operator_ij.re;
            },
        );
    }

    fn apply_position_step_ssf2cpu(&mut self) {
        apply_position_step_1c(&mut self.comps.c1.psi, &self.comps.workspace);
    }

    fn apply_momentum_step_ssf2cpu(
        &mut self,
        operator_x: &Array1<f64>,
        operator_y: &Array1<f64>,
    ) {
        let psi = &mut self.comps.c1.psi;
        let fft_x = &self.grid.x.fft;
        let fft_y = &self.grid.y.fft;

        ndfft_inplace_par(psi, fft_y, 1);
        ndfft_inplace_par(psi, fft_x, 0);

        Zip::indexed(psi.view_mut()).par_for_each(|(i, j), psi_ij| {
            *psi_ij *= operator_x[i] * operator_y[j];
        });

        ndifft_inplace_par(psi, fft_x, 0);
        ndifft_inplace_par(psi, fft_y, 1);
    }

    fn apply_rotating_step_ssf2cpu(
        &mut self,
        step: f64,
        omega: f64,
        reverse: bool,
    ) {
        if reverse {
            self.apply_rotating_step_y_ssf2cpu(step, omega);
            self.apply_rotating_step_x_ssf2cpu(step, omega);
        } else {
            self.apply_rotating_step_x_ssf2cpu(step, omega);
            self.apply_rotating_step_y_ssf2cpu(step, omega);
        }
    }

    fn apply_rotating_step_x_ssf2cpu(&mut self, step: f64, omega: f64) {
        let psi = &mut self.comps.c1.psi;
        let grid = &self.grid;
        let mass_inv = self.comps.c1.mass_inv;

        ndfft_inplace_par(psi, &grid.x.fft, 0);

        Zip::indexed(psi.view_mut()).par_for_each(|(i, j), psi_ij| {
            let px = grid.x.mom[i];
            let a = 0.5 * mass_inv * px * px + omega * grid.y.pos[j] * px;
            *psi_ij *= (-step * a).exp();
        });

        ndifft_inplace_par(psi, &grid.x.fft, 0);
    }

    fn apply_rotating_step_y_ssf2cpu(&mut self, step: f64, omega: f64) {
        let psi = &mut self.comps.c1.psi;
        let grid = &self.grid;
        let mass_inv = self.comps.c1.mass_inv;

        ndfft_inplace_par(psi, &grid.y.fft, 1);

        Zip::indexed(psi.view_mut()).par_for_each(|(i, j), psi_ij| {
            let py = grid.y.mom[j];
            let b = 0.5 * mass_inv * py * py - omega * grid.x.pos[i] * py;
            *psi_ij *= (-step * b).exp();
        });

        ndifft_inplace_par(psi, &grid.y.fft, 1);
    }

    pub(crate) fn ground_state_ssf2cpu(
        &mut self,
        mut dt: f64,
        max_iter: usize,
        convergence: Option<ResidualConvergence>,
    ) -> Result<ConvergenceStatus> {
        #[cfg(feature = "cuda")]
        self.sync_cpu()?;
        #[cfg(feature = "cuda")]
        self.gpu.state.dirty_cpu();

        self.normalize_cpu()?;

        let mut kinetic_operators =
            if self.frame.is_none() && self.ground_state_constraint.is_none() {
                let mut operator_x = Array1::zeros(self.grid.x.mom.len());
                let mut operator_y = Array1::zeros(self.grid.y.mom.len());
                self.build_kinetic_operator_cpu(
                    (&mut operator_x, &mut operator_y),
                    dt,
                );

                Some((operator_x, operator_y))
            } else {
                None
            };

        let max_iter = max_iter
            + usize::from(kinetic_operators.is_none() && (max_iter & 1) != 0);

        let mut omega = 0.0;
        let mut angular_momentum = 0.0;
        if let Some(constraint) = self.ground_state_constraint.as_mut() {
            constraint.reset(self.imaginary_time);
            angular_momentum = self
                .angular_momentum_with_norm_cpu(self.comps.c1.normalization);
        }

        let mut residual_controller = convergence.map(ResidualController::new);
        let convergence_enabled = convergence.is_some()
            || self.angular_momentum_convergence_enabled();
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
            let cycle_complete = (iter & 1) == 0;

            self.build_and_apply_position_step_ssf2cpu(0.5 * dt, midpoint);

            if let Some((operator_x, operator_y)) = &kinetic_operators {
                self.apply_momentum_step_ssf2cpu(operator_x, operator_y);
            } else {
                if let Some(frame) = &self.frame {
                    omega = (frame.omega)(midpoint);
                } else if !cycle_complete {
                    self.update_ground_state_omega(angular_momentum);
                    omega = self.ground_state_effective_omega().unwrap();
                }

                self.apply_rotating_step_ssf2cpu(dt, omega, cycle_complete);
            }

            self.apply_position_step_ssf2cpu();

            self.normalize_cpu()?;

            self.imaginary_time += dt;

            self.monitor_ground_state(iter, max_iter, dt, |condensate| {
                Ok(condensate.observables_cpu(condensate.imaginary_time))
            })?;

            if self.ground_state_constraint.is_some() && cycle_complete {
                angular_momentum = self.angular_momentum_with_norm_cpu(
                    self.comps.c1.normalization,
                );
            }

            let angular_satisfied = self.ground_state_angular_satisfied(
                angular_momentum,
                cycle_complete,
            );

            let residual_satisfied = residual_satisfied!(
                residual_controller, dt, iter == max_iter,
                cycle_complete: kinetic_operators.is_some() || cycle_complete,
                residual: {
                    let omega = self
                        .frame
                        .as_ref()
                        .map(|frame| (frame.omega)(self.imaginary_time))
                        .or_else(|| self.ground_state_effective_omega());
                    self.residual_cpu(self.imaginary_time, omega)
                },
                rebuild: if let Some((operator_x, operator_y)) =
                    &mut kinetic_operators
                {
                    self.build_kinetic_operator_cpu(
                        (operator_x, operator_y),
                        dt,
                    );
                }
            );

            if convergence_enabled && residual_satisfied && angular_satisfied {
                status = ConvergenceStatus::Converged;
                break;
            }
        }

        Ok(status)
    }
}
