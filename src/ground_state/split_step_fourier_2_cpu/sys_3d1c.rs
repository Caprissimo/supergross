use ndarray::{Array1, Zip};
use ndrustfft::{ndfft_inplace_par, ndifft_inplace_par};

use crate::condensate::Condensate;
use crate::error::Result;
use crate::ground_state::{
    AdaptiveResidualConvergence, ConvergenceStatus, ResidualController,
    residual_satisfied,
};
use crate::operators::cpu::apply_position_step_1c;
use crate::system::System3D1C;

impl Condensate<System3D1C> {
    fn build_and_apply_position_step_ssf2cpu(&mut self, step: f64, time: f64) {
        let psi = &mut self.comps.c1.psi;
        let operator = &mut self.workspace.cpu1;
        let x = &self.grid.x.pos;
        let y = &self.grid.y.pos;
        let z = &self.grid.z.pos;
        let v_ext = &self.comps.c1.v_ext;
        let v_int = &self.comps.c1.v_int;

        if self.dipolar_interaction.is_some() {
            let phi = self.workspace.cpu2.as_ref().unwrap();
            Zip::indexed(operator).and(psi).and(phi).par_for_each(
                |(i, j, k), operator_ijk, psi_ijk, phi_ijk| {
                    let v = v_ext((x[i], y[j], z[k]), time)
                        + v_int(psi_ijk.norm_sqr(), time)
                        + phi_ijk.re;
                    operator_ijk.re = (-step * v).exp();
                    *psi_ijk *= operator_ijk.re;
                },
            );
        } else {
            Zip::indexed(operator).and(psi).par_for_each(
                |(i, j, k), operator_ijk, psi_ijk| {
                    let v = v_ext((x[i], y[j], z[k]), time)
                        + v_int(psi_ijk.norm_sqr(), time);
                    operator_ijk.re = (-step * v).exp();
                    *psi_ijk *= operator_ijk.re;
                },
            );
        }
    }

    fn apply_position_step_ssf2cpu(&mut self) {
        apply_position_step_1c(&mut self.comps.c1.psi, &self.workspace.cpu1);
    }

    fn apply_momentum_step_ssf2cpu(
        &mut self,
        operator_x: &Array1<f64>,
        operator_y: &Array1<f64>,
        operator_z: &Array1<f64>,
    ) {
        let psi = &mut self.comps.c1.psi;
        let fft_x = &self.grid.x.fft;
        let fft_y = &self.grid.y.fft;
        let fft_z = &self.grid.z.fft;

        ndfft_inplace_par(psi, fft_z, 2);
        ndfft_inplace_par(psi, fft_y, 1);
        ndfft_inplace_par(psi, fft_x, 0);

        Zip::indexed(psi.view_mut()).par_for_each(|(i, j, k), psi_ijk| {
            *psi_ijk *= operator_x[i] * operator_y[j] * operator_z[k];
        });

        ndifft_inplace_par(psi, fft_x, 0);
        ndifft_inplace_par(psi, fft_y, 1);
        ndifft_inplace_par(psi, fft_z, 2);
    }

    fn apply_rotating_step_ssf2cpu(
        &mut self,
        step: f64,
        omega: (f64, f64, f64),
        reverse: bool,
    ) {
        if reverse {
            self.apply_rotating_step_z_ssf2cpu(step, omega);
            self.apply_rotating_step_y_ssf2cpu(step, omega);
            self.apply_rotating_step_x_ssf2cpu(step, omega);
        } else {
            self.apply_rotating_step_x_ssf2cpu(step, omega);
            self.apply_rotating_step_y_ssf2cpu(step, omega);
            self.apply_rotating_step_z_ssf2cpu(step, omega);
        }
    }

    fn apply_rotating_step_x_ssf2cpu(
        &mut self,
        step: f64,
        (_, omega_y, omega_z): (f64, f64, f64),
    ) {
        let psi = &mut self.comps.c1.psi;
        let grid = &self.grid;
        let mass_inv = self.comps.c1.mass_inv;

        ndfft_inplace_par(psi, &grid.x.fft, 0);

        Zip::indexed(psi.view_mut()).par_for_each(|(i, j, k), psi_ijk| {
            let px = grid.x.mom[i];
            let a = 0.5 * mass_inv * px * px
                + (omega_z * grid.y.pos[j] - omega_y * grid.z.pos[k]) * px;
            *psi_ijk *= (-step * a).exp();
        });

        ndifft_inplace_par(psi, &grid.x.fft, 0);
    }

    fn apply_rotating_step_y_ssf2cpu(
        &mut self,
        step: f64,
        (omega_x, _, omega_z): (f64, f64, f64),
    ) {
        let psi = &mut self.comps.c1.psi;
        let grid = &self.grid;
        let mass_inv = self.comps.c1.mass_inv;

        ndfft_inplace_par(psi, &grid.y.fft, 1);

        Zip::indexed(psi.view_mut()).par_for_each(|(i, j, k), psi_ijk| {
            let py = grid.y.mom[j];
            let b = 0.5 * mass_inv * py * py
                + (omega_x * grid.z.pos[k] - omega_z * grid.x.pos[i]) * py;
            *psi_ijk *= (-step * b).exp();
        });

        ndifft_inplace_par(psi, &grid.y.fft, 1);
    }

    fn apply_rotating_step_z_ssf2cpu(
        &mut self,
        step: f64,
        (omega_x, omega_y, _): (f64, f64, f64),
    ) {
        let psi = &mut self.comps.c1.psi;
        let grid = &self.grid;
        let mass_inv = self.comps.c1.mass_inv;

        ndfft_inplace_par(psi, &grid.z.fft, 2);

        Zip::indexed(psi.view_mut()).par_for_each(|(i, j, k), psi_ijk| {
            let pz = grid.z.mom[k];
            let c = 0.5 * mass_inv * pz * pz
                + (omega_y * grid.x.pos[i] - omega_x * grid.y.pos[j]) * pz;
            *psi_ijk *= (-step * c).exp();
        });

        ndifft_inplace_par(psi, &grid.z.fft, 2);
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

        let mut kinetic_operators =
            if self.frame.is_none() && self.ground_state_constraint.is_none() {
                let mut operator_x = Array1::zeros(self.grid.x.mom.len());
                let mut operator_y = Array1::zeros(self.grid.y.mom.len());
                let mut operator_z = Array1::zeros(self.grid.z.mom.len());
                self.build_kinetic_operator_cpu(
                    (&mut operator_x, &mut operator_y, &mut operator_z),
                    dt,
                );

                Some((operator_x, operator_y, operator_z))
            } else {
                None
            };

        let max_iter = max_iter.saturating_add(usize::from(
            kinetic_operators.is_none() && (max_iter & 1) != 0,
        ));

        let mut omega = (0.0, 0.0, 0.0);
        let mut angular_momentum = (0.0, 0.0, 0.0);
        if let Some(constraint) = self.ground_state_constraint.as_mut() {
            constraint.reset(self.imaginary_time);
            angular_momentum = self.angular_momentum_axes_with_norm_cpu(
                self.comps.c1.normalization,
            );
        }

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
                condensate.observables_cpu(condensate.imaginary_time)
            })?;
        }

        for iter in 1..=max_iter {
            let midpoint = self.imaginary_time + 0.5 * dt;
            let cycle_complete = (iter & 1) == 0;

            self.update_dipolar_potential_cpu(midpoint)?;
            self.build_and_apply_position_step_ssf2cpu(0.5 * dt, midpoint);

            if let Some((operator_x, operator_y, operator_z)) =
                &kinetic_operators
            {
                self.apply_momentum_step_ssf2cpu(
                    operator_x, operator_y, operator_z,
                );
            } else {
                if let Some(frame) = &self.frame {
                    omega = (frame.omega)(midpoint);
                } else if !cycle_complete {
                    omega =
                        self.update_ground_state_multiplier(angular_momentum);
                }

                self.apply_rotating_step_ssf2cpu(dt, omega, cycle_complete);
            }

            self.apply_position_step_ssf2cpu();

            self.normalize_cpu()?;

            self.imaginary_time += dt;

            self.monitor_ground_state(iter, max_iter, dt, |condensate| {
                condensate.observables_cpu(condensate.imaginary_time)
            })?;

            if self.ground_state_constraint.is_some() && cycle_complete {
                angular_momentum = self.angular_momentum_axes_with_norm_cpu(
                    self.comps.c1.normalization,
                );
            }

            let angular_satisfied = self.ground_state_constraint_satisfied(
                cycle_complete.then_some(angular_momentum),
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
                    self.residual_cpu(self.imaginary_time, omega)?
                },
                rebuild: if let Some((operator_x, operator_y, operator_z)) =
                    &mut kinetic_operators
                {
                    self.build_kinetic_operator_cpu(
                        (operator_x, operator_y, operator_z),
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
