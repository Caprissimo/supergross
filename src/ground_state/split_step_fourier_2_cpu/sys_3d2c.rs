use ndarray::{Array1, Zip};
use ndrustfft::{ndfft_inplace_par, ndifft_inplace_par};

use crate::components::ComponentId;
use crate::condensate::Condensate;
use crate::error::Result;
use crate::ground_state::{
    AdaptiveResidualConvergence, ConvergenceStatus, ResidualController,
    residual_satisfied,
};
use crate::operators::cpu::apply_position_step_2c;
use crate::system::System3D2C;

impl Condensate<System3D2C> {
    fn build_and_apply_position_step_ssf2cpu(&mut self, step: f64, time: f64) {
        let psi1 = &mut self.comps.c1.psi;
        let psi2 = &mut self.comps.c2.psi;
        let operator = &mut self.workspace.cpu1;
        let x = &self.grid.x.pos;
        let y = &self.grid.y.pos;
        let z = &self.grid.z.pos;
        let v_ext1 = &self.comps.c1.v_ext;
        let v_ext2 = &self.comps.c2.v_ext;
        let v_int1 = &self.comps.c1.v_int;
        let v_int2 = &self.comps.c2.v_int;

        Zip::indexed(psi1).and(psi2).and(operator).par_for_each(
            |(i, j, k), psi1_i, psi2_i, operator_i| {
                let n1 = psi1_i.norm_sqr();
                let n2 = psi2_i.norm_sqr();

                let v1 =
                    v_ext1((x[i], y[j], z[k]), time) + v_int1((n1, n2), time);
                let v2 =
                    v_ext2((x[i], y[j], z[k]), time) + v_int2((n1, n2), time);

                operator_i.re = (-step * v1).exp();
                operator_i.im = (-step * v2).exp();
                *psi1_i *= operator_i.re;
                *psi2_i *= operator_i.im;
            },
        );
    }

    fn apply_position_step_ssf2cpu(&mut self) {
        apply_position_step_2c(
            &mut self.comps.c1.psi,
            &mut self.comps.c2.psi,
            &self.workspace.cpu1,
        );
    }

    fn apply_momentum_step_ssf2cpu(
        &mut self,
        operator1_x: &Array1<f64>,
        operator1_y: &Array1<f64>,
        operator1_z: &Array1<f64>,
        operator2_x: &Array1<f64>,
        operator2_y: &Array1<f64>,
        operator2_z: &Array1<f64>,
    ) {
        let psi1 = &mut self.comps.c1.psi;
        let psi2 = &mut self.comps.c2.psi;
        let fft_x = &self.grid.x.fft;
        let fft_y = &self.grid.y.fft;
        let fft_z = &self.grid.z.fft;

        ndfft_inplace_par(psi1, fft_z, 2);
        ndfft_inplace_par(psi1, fft_y, 1);
        ndfft_inplace_par(psi1, fft_x, 0);
        ndfft_inplace_par(psi2, fft_z, 2);
        ndfft_inplace_par(psi2, fft_y, 1);
        ndfft_inplace_par(psi2, fft_x, 0);

        Zip::indexed(psi1.view_mut())
            .and(psi2.view_mut())
            .par_for_each(|(i, j, k), psi1_ijk, psi2_ijk| {
                *psi1_ijk *= operator1_x[i] * operator1_y[j] * operator1_z[k];
                *psi2_ijk *= operator2_x[i] * operator2_y[j] * operator2_z[k];
            });

        ndifft_inplace_par(psi2, fft_x, 0);
        ndifft_inplace_par(psi2, fft_y, 1);
        ndifft_inplace_par(psi2, fft_z, 2);
        ndifft_inplace_par(psi1, fft_x, 0);
        ndifft_inplace_par(psi1, fft_y, 1);
        ndifft_inplace_par(psi1, fft_z, 2);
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
        let psi1 = &mut self.comps.c1.psi;
        let psi2 = &mut self.comps.c2.psi;
        let grid = &self.grid;
        let mass_inv1 = self.comps.c1.mass_inv;
        let mass_inv2 = self.comps.c2.mass_inv;

        ndfft_inplace_par(psi1, &grid.x.fft, 0);
        ndfft_inplace_par(psi2, &grid.x.fft, 0);

        Zip::indexed(psi1.view_mut())
            .and(psi2.view_mut())
            .par_for_each(|(i, j, k), psi1_ijk, psi2_ijk| {
                let px = grid.x.mom[i];
                let rotation =
                    (omega_z * grid.y.pos[j] - omega_y * grid.z.pos[k]) * px;
                let a1 = 0.5 * mass_inv1 * px * px + rotation;
                let a2 = 0.5 * mass_inv2 * px * px + rotation;
                *psi1_ijk *= (-step * a1).exp();
                *psi2_ijk *= (-step * a2).exp();
            });

        ndifft_inplace_par(psi2, &grid.x.fft, 0);
        ndifft_inplace_par(psi1, &grid.x.fft, 0);
    }

    fn apply_rotating_step_y_ssf2cpu(
        &mut self,
        step: f64,
        (omega_x, _, omega_z): (f64, f64, f64),
    ) {
        let psi1 = &mut self.comps.c1.psi;
        let psi2 = &mut self.comps.c2.psi;
        let grid = &self.grid;
        let mass_inv1 = self.comps.c1.mass_inv;
        let mass_inv2 = self.comps.c2.mass_inv;

        ndfft_inplace_par(psi1, &grid.y.fft, 1);
        ndfft_inplace_par(psi2, &grid.y.fft, 1);

        Zip::indexed(psi1.view_mut())
            .and(psi2.view_mut())
            .par_for_each(|(i, j, k), psi1_ijk, psi2_ijk| {
                let py = grid.y.mom[j];
                let rotation =
                    (omega_x * grid.z.pos[k] - omega_z * grid.x.pos[i]) * py;
                let b1 = 0.5 * mass_inv1 * py * py + rotation;
                let b2 = 0.5 * mass_inv2 * py * py + rotation;
                *psi1_ijk *= (-step * b1).exp();
                *psi2_ijk *= (-step * b2).exp();
            });

        ndifft_inplace_par(psi2, &grid.y.fft, 1);
        ndifft_inplace_par(psi1, &grid.y.fft, 1);
    }

    fn apply_rotating_step_z_ssf2cpu(
        &mut self,
        step: f64,
        (omega_x, omega_y, _): (f64, f64, f64),
    ) {
        let psi1 = &mut self.comps.c1.psi;
        let psi2 = &mut self.comps.c2.psi;
        let grid = &self.grid;
        let mass_inv1 = self.comps.c1.mass_inv;
        let mass_inv2 = self.comps.c2.mass_inv;

        ndfft_inplace_par(psi1, &grid.z.fft, 2);
        ndfft_inplace_par(psi2, &grid.z.fft, 2);

        Zip::indexed(psi1.view_mut())
            .and(psi2.view_mut())
            .par_for_each(|(i, j, k), psi1_ijk, psi2_ijk| {
                let pz = grid.z.mom[k];
                let rotation =
                    (omega_y * grid.x.pos[i] - omega_x * grid.y.pos[j]) * pz;
                let c1 = 0.5 * mass_inv1 * pz * pz + rotation;
                let c2 = 0.5 * mass_inv2 * pz * pz + rotation;
                *psi1_ijk *= (-step * c1).exp();
                *psi2_ijk *= (-step * c2).exp();
            });

        ndifft_inplace_par(psi2, &grid.z.fft, 2);
        ndifft_inplace_par(psi1, &grid.z.fft, 2);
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
                let mut operator1_x = Array1::zeros(self.grid.x.mom.len());
                let mut operator1_y = Array1::zeros(self.grid.y.mom.len());
                let mut operator1_z = Array1::zeros(self.grid.z.mom.len());
                let mut operator2_x = Array1::zeros(self.grid.x.mom.len());
                let mut operator2_y = Array1::zeros(self.grid.y.mom.len());
                let mut operator2_z = Array1::zeros(self.grid.z.mom.len());
                self.build_kinetic_operator_cpu(
                    (&mut operator1_x, &mut operator1_y, &mut operator1_z),
                    (&mut operator2_x, &mut operator2_y, &mut operator2_z),
                    dt,
                );

                Some((
                    operator1_x,
                    operator1_y,
                    operator1_z,
                    operator2_x,
                    operator2_y,
                    operator2_z,
                ))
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
            angular_momentum = self.mean_angular_momentum_axes_cpu();
        }

        let mut residual_controller = convergence.map(ResidualController::new);
        let convergence_enabled = convergence.is_some()
            || self.vector_constraint_convergence_enabled();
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

            if let Some((
                operator1_x,
                operator1_y,
                operator1_z,
                operator2_x,
                operator2_y,
                operator2_z,
            )) = &kinetic_operators
            {
                self.apply_momentum_step_ssf2cpu(
                    operator1_x,
                    operator1_y,
                    operator1_z,
                    operator2_x,
                    operator2_y,
                    operator2_z,
                );
            } else {
                if let Some(frame) = &self.frame {
                    omega = (frame.omega)(midpoint);
                } else if !cycle_complete {
                    omega = self.update_vector_multiplier(angular_momentum);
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
                angular_momentum = self.mean_angular_momentum_axes_cpu();
            }

            let angular_satisfied = self.vector_constraint_satisfied(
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
                    let residual1 =
                        self.residual_cpu(ComponentId::First, self.imaginary_time, omega);
                    let residual2 =
                        self.residual_cpu(ComponentId::Second, self.imaginary_time, omega);
                    residual1.max(residual2)
                },
                rebuild: if let Some((
                    operator1_x, operator1_y, operator1_z,
                    operator2_x, operator2_y, operator2_z
                )) = &mut kinetic_operators {
                    self.build_kinetic_operator_cpu(
                        (operator1_x, operator1_y, operator1_z),
                        (operator2_x, operator2_y, operator2_z),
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
