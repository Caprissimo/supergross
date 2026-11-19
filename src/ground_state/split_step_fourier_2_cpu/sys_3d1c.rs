use ndarray::{Array1, Zip};
use ndrustfft::{ndfft_inplace_par, ndifft_inplace_par};

use crate::condensate::Condensate;
use crate::error::Result;
use crate::ground_state::{
    ConvergenceStatus, ResidualController, ResidualConvergence,
    residual_satisfied,
};
use crate::operators::cpu::apply_position_step_1c;
use crate::system::System3D1C;

impl Condensate<System3D1C> {
    fn build_and_apply_position_step_ssf2cpu(&mut self, step: f64, time: f64) {
        let psi = &mut self.comps.c1.psi;
        let operator = &mut self.comps.workspace;
        let x = &self.grid.x.pos;
        let y = &self.grid.y.pos;
        let z = &self.grid.z.pos;
        let v_ext = &self.comps.c1.v_ext;
        let v_int = &self.comps.c1.v_int;

        if let Some(dipolar) = &self.dipolar_interaction {
            Zip::indexed(operator)
                .and(psi)
                .and(&dipolar.workspace_cpu)
                .par_for_each(|(i, j, k), operator_ijk, psi_ijk, phi_ijk| {
                    let v = v_ext((x[i], y[j], z[k]), time)
                        + v_int(psi_ijk.norm_sqr(), time)
                        + phi_ijk.re;
                    operator_ijk.re = (-step * v).exp();
                    *psi_ijk *= operator_ijk.re;
                });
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
        apply_position_step_1c(&mut self.comps.c1.psi, &self.comps.workspace);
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

        let mut kinetic_operator_x = Array1::zeros(self.grid.x.mom.len());
        let mut kinetic_operator_y = Array1::zeros(self.grid.y.mom.len());
        let mut kinetic_operator_z = Array1::zeros(self.grid.z.mom.len());
        self.build_kinetic_operator_cpu(
            (
                &mut kinetic_operator_x,
                &mut kinetic_operator_y,
                &mut kinetic_operator_z,
            ),
            dt,
        );

        let mut residual_controller = convergence.map(ResidualController::new);
        let mut status = if convergence.is_some() {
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

            self.update_dipolar_potential_cpu(midpoint)?;
            self.build_and_apply_position_step_ssf2cpu(0.5 * dt, midpoint);

            self.apply_momentum_step_ssf2cpu(
                &kinetic_operator_x,
                &kinetic_operator_y,
                &kinetic_operator_z,
            );

            self.apply_position_step_ssf2cpu();

            self.normalize_cpu()?;

            self.imaginary_time += dt;

            self.monitor_ground_state(iter, max_iter, dt, |condensate| {
                condensate.observables_cpu(condensate.imaginary_time)
            })?;

            let residual_satisfied = residual_satisfied!(
                residual_controller, dt, iter == max_iter,
                cycle_complete: true,
                residual: self.residual_cpu(self.imaginary_time)?,
                rebuild: self.build_kinetic_operator_cpu(
                    (
                        &mut kinetic_operator_x,
                        &mut kinetic_operator_y,
                        &mut kinetic_operator_z,
                    ),
                    dt,
                )
            );

            if convergence.is_some() && residual_satisfied {
                status = ConvergenceStatus::Converged;
                break;
            }
        }

        Ok(status)
    }
}
