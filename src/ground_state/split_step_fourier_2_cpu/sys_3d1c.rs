use ndarray::{Array1, Array3, Zip};
use ndrustfft::{FftHandler, ndfft_inplace_par, ndifft_inplace_par};
use num_complex::Complex;

use crate::condensate::Condensate;
use crate::error::Result;
use crate::ground_state::{
    ConvergenceStatus, ResidualController, ResidualConvergence,
    ResidualDecision,
};
use crate::numerics::normalize_component;
use crate::operators::cpu::build_kinetic_operator_3d;
use crate::system::{Interaction1C, System3D1C, Trap3D};

fn apply_position_step(
    psi: &mut Array3<Complex<f64>>,
    x: &Array1<f64>,
    y: &Array1<f64>,
    z: &Array1<f64>,
    step: f64,
    time: f64,
    v_ext: &Trap3D,
    v_int: &Interaction1C,
) {
    Zip::indexed(psi).par_for_each(|(i, j, k), psi_ijk| {
        let v =
            v_ext((x[i], y[j], z[k]), time) + v_int(psi_ijk.norm_sqr(), time);
        *psi_ijk *= (-step * v).exp();
    });
}

fn apply_momentum_step(
    psi: &mut Array3<Complex<f64>>,
    operator_x: &Array1<f64>,
    operator_y: &Array1<f64>,
    operator_z: &Array1<f64>,
    fft_x: &FftHandler<f64>,
    fft_y: &FftHandler<f64>,
    fft_z: &FftHandler<f64>,
) {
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

impl Condensate<System3D1C> {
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

        normalize_component(
            &mut self.comps.c1.psi,
            self.grid.dxdydz,
            self.comps.c1.normalization,
        )?;

        let mut kinetic_operator_x = Array1::zeros(self.grid.x.mom.len());
        let mut kinetic_operator_y = Array1::zeros(self.grid.y.mom.len());
        let mut kinetic_operator_z = Array1::zeros(self.grid.z.mom.len());
        build_kinetic_operator_3d(
            (&self.grid.x.mom, &self.grid.y.mom, &self.grid.z.mom),
            (
                &mut kinetic_operator_x,
                &mut kinetic_operator_y,
                &mut kinetic_operator_z,
            ),
            dt,
            self.comps.c1.mass_inv,
        );

        let mut residual_controller = convergence.map(ResidualController::new);
        let mut status = if convergence.is_some() {
            ConvergenceStatus::NotConverged
        } else {
            ConvergenceStatus::NotChecked
        };

        for iter in 1..=max_iter {
            let midpoint = self.imaginary_time + 0.5 * dt;

            apply_position_step(
                &mut self.comps.c1.psi,
                &self.grid.x.pos,
                &self.grid.y.pos,
                &self.grid.z.pos,
                0.5 * dt,
                midpoint,
                &self.comps.c1.v_ext,
                &self.comps.c1.v_int,
            );

            apply_momentum_step(
                &mut self.comps.c1.psi,
                &kinetic_operator_x,
                &kinetic_operator_y,
                &kinetic_operator_z,
                &self.grid.x.fft,
                &self.grid.y.fft,
                &self.grid.z.fft,
            );

            apply_position_step(
                &mut self.comps.c1.psi,
                &self.grid.x.pos,
                &self.grid.y.pos,
                &self.grid.z.pos,
                0.5 * dt,
                midpoint,
                &self.comps.c1.v_ext,
                &self.comps.c1.v_int,
            );

            normalize_component(
                &mut self.comps.c1.psi,
                self.grid.dxdydz,
                self.comps.c1.normalization,
            )?;

            self.imaginary_time += dt;

            // TODO: Add proper progress printing
            if iter % 1000 == 0 {
                println!("iteration {iter}/{max_iter}");
            }

            let Some(controller) = residual_controller.as_mut() else {
                continue;
            };

            if !controller.should_check(dt) && iter != max_iter {
                continue;
            }

            let residual = self.residual_cpu(self.imaginary_time);

            match controller.observe(residual) {
                ResidualDecision::Continue => {}
                ResidualDecision::Converged => {
                    status = ConvergenceStatus::Converged;
                    break;
                }
                ResidualDecision::ReduceStep { factor } => {
                    dt *= factor;
                    build_kinetic_operator_3d(
                        (&self.grid.x.mom, &self.grid.y.mom, &self.grid.z.mom),
                        (
                            &mut kinetic_operator_x,
                            &mut kinetic_operator_y,
                            &mut kinetic_operator_z,
                        ),
                        dt,
                        self.comps.c1.mass_inv,
                    );
                }
            }
        }

        Ok(status)
    }
}
