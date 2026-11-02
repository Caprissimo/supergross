use ndarray::{Array1, Zip};
use ndrustfft::{ndfft_inplace_par, ndifft_inplace_par};

use crate::condensate::Condensate;
use crate::error::Result;
use crate::ground_state::{
    ConvergenceStatus, ResidualController, ResidualConvergence,
    residual_converged,
};
use crate::monitor::GroundStateInfo;
use crate::numerics::normalize_component_cpu;
use crate::system::System1D1C;

impl Condensate<System1D1C> {
    fn apply_position_step_ssf2cpu(&mut self, step: f64, time: f64) {
        let psi = &mut self.comps.c1.psi;
        let x = &self.grid.x.pos;
        let v_ext = &self.comps.c1.v_ext;
        let v_int = &self.comps.c1.v_int;

        Zip::from(psi).and(x).par_for_each(|psi_i, &x_i| {
            let v = v_ext(x_i, time) + v_int(psi_i.norm_sqr(), time);
            *psi_i *= (-step * v).exp();
        });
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
        convergence: Option<ResidualConvergence>,
    ) -> Result<ConvergenceStatus> {
        #[cfg(feature = "cuda")]
        self.sync_cpu()?;
        #[cfg(feature = "cuda")]
        self.gpu.state.dirty_cpu();

        normalize_component_cpu(
            &mut self.comps.c1.psi,
            self.grid.x.spacing,
            self.comps.c1.normalization,
        )?;

        let mut kinetic_operator = Array1::zeros(self.grid.x.mom.len());
        self.build_kinetic_operator_cpu(&mut kinetic_operator, dt);

        if let Some(monitor) = self.ground_state_monitor.as_mut() {
            monitor.start_run();
        }

        let mut residual_controller = convergence.map(ResidualController::new);
        let mut status = if convergence.is_some() {
            ConvergenceStatus::NotConverged
        } else {
            ConvergenceStatus::NotChecked
        };

        for iter in 1..=max_iter {
            let midpoint = self.imaginary_time + 0.5 * dt;

            self.apply_position_step_ssf2cpu(0.5 * dt, midpoint);

            self.apply_momentum_step_ssf2cpu(&kinetic_operator);

            self.apply_position_step_ssf2cpu(0.5 * dt, midpoint);

            normalize_component_cpu(
                &mut self.comps.c1.psi,
                self.grid.x.spacing,
                self.comps.c1.normalization,
            )?;

            self.imaginary_time += dt;

            if let Some(monitor) = self.ground_state_monitor.as_mut() {
                monitor.observe(
                    iter,
                    GroundStateInfo {
                        iteration: iter,
                        max_iterations: max_iter,
                        time: self.imaginary_time,
                        dt,
                    },
                );
            }

            if residual_converged!(
                residual_controller, dt, iter == max_iter,
                residual: self.residual_cpu(self.imaginary_time),
                rebuild: self.build_kinetic_operator_cpu(
                    &mut kinetic_operator,
                    dt,
                )
            ) {
                status = ConvergenceStatus::Converged;
                break;
            }
        }

        Ok(status)
    }
}
