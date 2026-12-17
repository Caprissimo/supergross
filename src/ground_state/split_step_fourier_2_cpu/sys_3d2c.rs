use ndarray::parallel::prelude::*;
use ndarray::{Array1, Zip};
use ndrustfft::{ndfft_inplace_par, ndifft_inplace_par};

use crate::components::ComponentId;
use crate::condensate::Condensate;
use crate::error::Result;
use crate::ground_state::{
    AdaptiveResidualConvergence, ConvergenceStatus, ResidualController,
    residual_satisfied,
};
use crate::numerics::MIN_PAR_LEN;
use crate::operators::cpu::{
    RotatingOperator3D, apply_position_step_2c, apply_rotating_step_3d,
};
use crate::system::System3D2C;

impl Condensate<System3D2C> {
    fn build_and_apply_position_step_ssf2cpu(&mut self, step: f64, time: f64) {
        let psi1 = &mut self.comps.c1.psi;
        let psi2 = &mut self.comps.c2.psi;
        let op = &mut self.workspace.cpu1;
        let x = &self.grid.x.pos;
        let y = &self.grid.y.pos;
        let z = &self.grid.z.pos;
        let v_ext1 = &self.comps.c1.v_ext;
        let v_ext2 = &self.comps.c2.v_ext;
        let v_int1 = &self.comps.c1.v_int;
        let v_int2 = &self.comps.c2.v_int;

        Zip::indexed(psi1)
            .and(psi2)
            .and(op)
            .into_par_iter()
            .with_min_len(MIN_PAR_LEN)
            .for_each(|((i, j, k), psi1_i, psi2_i, op_i)| {
                let n1 = psi1_i.norm_sqr();
                let n2 = psi2_i.norm_sqr();

                let v1 =
                    v_ext1((x[i], y[j], z[k]), time) + v_int1((n1, n2), time);
                let v2 =
                    v_ext2((x[i], y[j], z[k]), time) + v_int2((n1, n2), time);

                op_i.re = (-step * v1).exp();
                op_i.im = (-step * v2).exp();
                *psi1_i *= op_i.re;
                *psi2_i *= op_i.im;
            });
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
        op1_x: &Array1<f64>,
        op1_y: &Array1<f64>,
        op1_z: &Array1<f64>,
        op2_x: &Array1<f64>,
        op2_y: &Array1<f64>,
        op2_z: &Array1<f64>,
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
            .into_par_iter()
            .with_min_len(MIN_PAR_LEN)
            .for_each(|((i, j, k), psi1_ijk, psi2_ijk)| {
                *psi1_ijk *= op1_x[i] * op1_y[j] * op1_z[k];
                *psi2_ijk *= op2_x[i] * op2_y[j] * op2_z[k];
            });

        ndifft_inplace_par(psi2, fft_x, 0);
        ndifft_inplace_par(psi2, fft_y, 1);
        ndifft_inplace_par(psi2, fft_z, 2);
        ndifft_inplace_par(psi1, fft_x, 0);
        ndifft_inplace_par(psi1, fft_y, 1);
        ndifft_inplace_par(psi1, fft_z, 2);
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

        let mut op_kinetic =
            if self.frame.is_none() && self.ground_state_constraint.is_none() {
                let mut op1_x = Array1::zeros(self.grid.x.mom.len());
                let mut op1_y = Array1::zeros(self.grid.y.mom.len());
                let mut op1_z = Array1::zeros(self.grid.z.mom.len());
                let mut op2_x = Array1::zeros(self.grid.x.mom.len());
                let mut op2_y = Array1::zeros(self.grid.y.mom.len());
                let mut op2_z = Array1::zeros(self.grid.z.mom.len());
                self.build_kinetic_operator_cpu(
                    (&mut op1_x, &mut op1_y, &mut op1_z),
                    (&mut op2_x, &mut op2_y, &mut op2_z),
                    dt,
                );
                Some((op1_x, op1_y, op1_z, op2_x, op2_y, op2_z))
            } else {
                None
            };

        let mut op_rotating = op_kinetic.is_none().then(|| {
            (
                RotatingOperator3D::new(&self.grid),
                RotatingOperator3D::new(&self.grid),
            )
        });
        let mut op_omega = None;

        let max_iter = max_iter.saturating_add(usize::from(
            op_kinetic.is_none() && (max_iter & 1) != 0,
        ));

        let mut omega = (0.0, 0.0, 0.0);
        let mut angular_momentum = (0.0, 0.0, 0.0);
        if let Some(constraint) = self.ground_state_constraint.as_mut() {
            constraint.reset(self.imaginary_time);
            angular_momentum = self.mean_angular_momentum_axes_normalized_cpu();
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
            monitor.start_run()?;
            self.monitor_ground_state(0, max_iter, dt, |condensate| {
                condensate.observables_cpu(condensate.imaginary_time)
            })?;
        }

        for iter in 1..=max_iter {
            #[cfg(feature = "cuda")]
            self.gpu.state.dirty_cpu();

            let midpoint = self.imaginary_time + 0.5 * dt;
            let cycle_complete = (iter & 1) == 0;

            self.build_and_apply_position_step_ssf2cpu(0.5 * dt, midpoint);

            if let Some((op1_x, op1_y, op1_z, op2_x, op2_y, op2_z)) =
                &op_kinetic
            {
                self.apply_momentum_step_ssf2cpu(
                    op1_x, op1_y, op1_z, op2_x, op2_y, op2_z,
                );
            } else if let Some((op1, op2)) = &mut op_rotating {
                if let Some(frame) = &self.frame {
                    omega = (frame.omega)(midpoint);
                } else if !cycle_complete {
                    omega = self.update_vector_multiplier(angular_momentum);
                }

                if op_omega != Some(omega) {
                    self.build_rotating_operator_cpu(
                        op1, op2, dt, omega, op_omega,
                    );
                    op_omega = Some(omega);
                }

                apply_rotating_step_3d(
                    &mut self.comps.c1.psi,
                    &self.grid,
                    op1,
                    cycle_complete,
                );
                apply_rotating_step_3d(
                    &mut self.comps.c2.psi,
                    &self.grid,
                    op2,
                    cycle_complete,
                );
            }

            self.apply_position_step_ssf2cpu();

            self.normalize_cpu()?;

            self.imaginary_time += dt;

            self.monitor_ground_state(iter, max_iter, dt, |condensate| {
                condensate.observables_cpu(condensate.imaginary_time)
            })?;

            if self.ground_state_constraint.is_some() && cycle_complete {
                angular_momentum =
                    self.mean_angular_momentum_axes_normalized_cpu();
            }

            let angular_satisfied = self.vector_constraint_satisfied(
                cycle_complete.then_some(angular_momentum),
            );

            let residual_satisfied = residual_satisfied!(
                residual_controller, dt, iter == max_iter,
                cycle_complete: op_kinetic.is_some() || cycle_complete,
                residual: {
                    let omega = self
                        .frame
                        .as_ref()
                        .map(|frame| (frame.omega)(self.imaginary_time))
                        .or_else(|| self.ground_state_effective_omega());
                    let residual1 =
                        self.residual_cpu(ComponentId::First, self.imaginary_time, omega)?;
                    let residual2 =
                        self.residual_cpu(ComponentId::Second, self.imaginary_time, omega)?;
                    residual1.max(residual2)
                },
                rebuild: if let Some((
                    op1_x, op1_y, op1_z,
                    op2_x, op2_y, op2_z
                )) = &mut op_kinetic {
                    self.build_kinetic_operator_cpu(
                        (op1_x, op1_y, op1_z),
                        (op2_x, op2_y, op2_z),
                        dt,
                    );
                } else {
                    op_omega = None;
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
