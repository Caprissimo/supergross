use ndarray::{Array1, Array3, Zip};
use ndrustfft::{FftHandler, ndfft_inplace_par, ndifft_inplace_par};
use num_complex::Complex;

use crate::components::ComponentId;
use crate::condensate::Condensate;
use crate::error::Result;
use crate::ground_state::{
    ConvergenceStatus, ResidualController, ResidualConvergence,
    ResidualDecision,
};
use crate::numerics::normalize_component;
use crate::operators::cpu::build_kinetic_operator_3d;
use crate::system::{Interaction2C, System3D2C, Trap3D};

fn apply_position_step(
    psi1: &mut Array3<Complex<f64>>,
    psi2: &mut Array3<Complex<f64>>,
    x: &Array1<f64>,
    y: &Array1<f64>,
    z: &Array1<f64>,
    step: f64,
    time: f64,
    v_ext1: &Trap3D,
    v_ext2: &Trap3D,
    v_int1: &Interaction2C,
    v_int2: &Interaction2C,
) {
    Zip::indexed(psi1)
        .and(psi2)
        .par_for_each(|(i, j, k), psi1_i, psi2_i| {
            let n1 = psi1_i.norm_sqr();
            let n2 = psi2_i.norm_sqr();

            let v1 = v_ext1((x[i], y[j], z[k]), time) + v_int1((n1, n2), time);
            let v2 = v_ext2((x[i], y[j], z[k]), time) + v_int2((n1, n2), time);

            *psi1_i *= (-step * v1).exp();
            *psi2_i *= (-step * v2).exp();
        });
}

fn apply_momentum_step(
    psi1: &mut Array3<Complex<f64>>,
    psi2: &mut Array3<Complex<f64>>,
    operator1_x: &Array1<f64>,
    operator1_y: &Array1<f64>,
    operator1_z: &Array1<f64>,
    operator2_x: &Array1<f64>,
    operator2_y: &Array1<f64>,
    operator2_z: &Array1<f64>,
    fft_x: &FftHandler<f64>,
    fft_y: &FftHandler<f64>,
    fft_z: &FftHandler<f64>,
) {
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

impl Condensate<System3D2C> {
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
        normalize_component(
            &mut self.comps.c2.psi,
            self.grid.dxdydz,
            self.comps.c2.normalization,
        )?;

        let mut kinetic_operator_c1_x = Array1::zeros(self.grid.x.mom.len());
        let mut kinetic_operator_c1_y = Array1::zeros(self.grid.y.mom.len());
        let mut kinetic_operator_c1_z = Array1::zeros(self.grid.z.mom.len());
        build_kinetic_operator_3d(
            (&self.grid.x.mom, &self.grid.y.mom, &self.grid.z.mom),
            (
                &mut kinetic_operator_c1_x,
                &mut kinetic_operator_c1_y,
                &mut kinetic_operator_c1_z,
            ),
            dt,
            self.comps.c1.mass_inv,
        );
        let mut kinetic_operator_c2_x = Array1::zeros(self.grid.x.mom.len());
        let mut kinetic_operator_c2_y = Array1::zeros(self.grid.y.mom.len());
        let mut kinetic_operator_c2_z = Array1::zeros(self.grid.z.mom.len());
        build_kinetic_operator_3d(
            (&self.grid.x.mom, &self.grid.y.mom, &self.grid.z.mom),
            (
                &mut kinetic_operator_c2_x,
                &mut kinetic_operator_c2_y,
                &mut kinetic_operator_c2_z,
            ),
            dt,
            self.comps.c2.mass_inv,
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
                &mut self.comps.c2.psi,
                &self.grid.x.pos,
                &self.grid.y.pos,
                &self.grid.z.pos,
                0.5 * dt,
                midpoint,
                &self.comps.c1.v_ext,
                &self.comps.c2.v_ext,
                &self.comps.c1.v_int,
                &self.comps.c2.v_int,
            );

            apply_momentum_step(
                &mut self.comps.c1.psi,
                &mut self.comps.c2.psi,
                &kinetic_operator_c1_x,
                &kinetic_operator_c1_y,
                &kinetic_operator_c1_z,
                &kinetic_operator_c2_x,
                &kinetic_operator_c2_y,
                &kinetic_operator_c2_z,
                &self.grid.x.fft,
                &self.grid.y.fft,
                &self.grid.z.fft,
            );

            apply_position_step(
                &mut self.comps.c1.psi,
                &mut self.comps.c2.psi,
                &self.grid.x.pos,
                &self.grid.y.pos,
                &self.grid.z.pos,
                0.5 * dt,
                midpoint,
                &self.comps.c1.v_ext,
                &self.comps.c2.v_ext,
                &self.comps.c1.v_int,
                &self.comps.c2.v_int,
            );

            normalize_component(
                &mut self.comps.c1.psi,
                self.grid.dxdydz,
                self.comps.c1.normalization,
            )?;
            normalize_component(
                &mut self.comps.c2.psi,
                self.grid.dxdydz,
                self.comps.c2.normalization,
            )?;

            self.imaginary_time += dt;

            if iter % 1000 == 0 {
                println!("iteration {iter}/{max_iter}");
            }

            let Some(controller) = residual_controller.as_mut() else {
                continue;
            };

            if !controller.should_check(dt) && iter != max_iter {
                continue;
            }

            let residual1 =
                self.residual_cpu(ComponentId::First, self.imaginary_time);
            let residual2 =
                self.residual_cpu(ComponentId::Second, self.imaginary_time);
            let residual = residual1.max(residual2);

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
                            &mut kinetic_operator_c1_x,
                            &mut kinetic_operator_c1_y,
                            &mut kinetic_operator_c1_z,
                        ),
                        dt,
                        self.comps.c1.mass_inv,
                    );
                    build_kinetic_operator_3d(
                        (&self.grid.x.mom, &self.grid.y.mom, &self.grid.z.mom),
                        (
                            &mut kinetic_operator_c2_x,
                            &mut kinetic_operator_c2_y,
                            &mut kinetic_operator_c2_z,
                        ),
                        dt,
                        self.comps.c2.mass_inv,
                    );
                }
            }
        }

        Ok(status)
    }
}
