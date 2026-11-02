use ndarray::{Array1, Zip};
use ndrustfft::{ndfft_inplace_par, ndifft_inplace_par};

use crate::components::ComponentId;
use crate::condensate::Condensate;
use crate::error::Result;
use crate::ground_state::{
    ConvergenceStatus, ResidualController, ResidualConvergence,
    residual_converged,
};
use crate::monitor::GroundStateInfo;
use crate::numerics::normalize_component_cpu;
use crate::system::System3D2C;

impl Condensate<System3D2C> {
    fn apply_position_step_ssf2cpu(&mut self, step: f64, time: f64) {
        let psi1 = &mut self.comps.c1.psi;
        let psi2 = &mut self.comps.c2.psi;
        let x = &self.grid.x.pos;
        let y = &self.grid.y.pos;
        let z = &self.grid.z.pos;
        let v_ext1 = &self.comps.c1.v_ext;
        let v_ext2 = &self.comps.c2.v_ext;
        let v_int1 = &self.comps.c1.v_int;
        let v_int2 = &self.comps.c2.v_int;

        Zip::indexed(psi1).and(psi2).par_for_each(
            |(i, j, k), psi1_i, psi2_i| {
                let n1 = psi1_i.norm_sqr();
                let n2 = psi2_i.norm_sqr();

                let v1 =
                    v_ext1((x[i], y[j], z[k]), time) + v_int1((n1, n2), time);
                let v2 =
                    v_ext2((x[i], y[j], z[k]), time) + v_int2((n1, n2), time);

                *psi1_i *= (-step * v1).exp();
                *psi2_i *= (-step * v2).exp();
            },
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
            self.grid.dxdydz,
            self.comps.c1.normalization,
        )?;
        normalize_component_cpu(
            &mut self.comps.c2.psi,
            self.grid.dxdydz,
            self.comps.c2.normalization,
        )?;

        let mut kinetic_operator_c1_x = Array1::zeros(self.grid.x.mom.len());
        let mut kinetic_operator_c1_y = Array1::zeros(self.grid.y.mom.len());
        let mut kinetic_operator_c1_z = Array1::zeros(self.grid.z.mom.len());
        let mut kinetic_operator_c2_x = Array1::zeros(self.grid.x.mom.len());
        let mut kinetic_operator_c2_y = Array1::zeros(self.grid.y.mom.len());
        let mut kinetic_operator_c2_z = Array1::zeros(self.grid.z.mom.len());
        self.build_kinetic_operator_cpu(
            (
                &mut kinetic_operator_c1_x,
                &mut kinetic_operator_c1_y,
                &mut kinetic_operator_c1_z,
            ),
            (
                &mut kinetic_operator_c2_x,
                &mut kinetic_operator_c2_y,
                &mut kinetic_operator_c2_z,
            ),
            dt,
        );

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

            self.apply_momentum_step_ssf2cpu(
                &kinetic_operator_c1_x,
                &kinetic_operator_c1_y,
                &kinetic_operator_c1_z,
                &kinetic_operator_c2_x,
                &kinetic_operator_c2_y,
                &kinetic_operator_c2_z,
            );

            self.apply_position_step_ssf2cpu(0.5 * dt, midpoint);

            normalize_component_cpu(
                &mut self.comps.c1.psi,
                self.grid.dxdydz,
                self.comps.c1.normalization,
            )?;
            normalize_component_cpu(
                &mut self.comps.c2.psi,
                self.grid.dxdydz,
                self.comps.c2.normalization,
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
                residual: {
                    let residual1 =
                        self.residual_cpu(ComponentId::First, self.imaginary_time);
                    let residual2 =
                        self.residual_cpu(ComponentId::Second, self.imaginary_time);
                    residual1.max(residual2)
                },
                rebuild: self.build_kinetic_operator_cpu(
                    (
                        &mut kinetic_operator_c1_x,
                        &mut kinetic_operator_c1_y,
                        &mut kinetic_operator_c1_z,
                    ),
                    (
                        &mut kinetic_operator_c2_x,
                        &mut kinetic_operator_c2_y,
                        &mut kinetic_operator_c2_z,
                    ),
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
