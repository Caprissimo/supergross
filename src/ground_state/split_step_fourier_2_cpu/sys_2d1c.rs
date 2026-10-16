use ndarray::{Array1, Array2, Zip};
use ndrustfft::{FftHandler, ndfft_inplace_par, ndifft_inplace_par};
use num_complex::Complex;

use crate::condensate::Condensate;
use crate::error::Result;
use crate::ground_state::{
    ResidualController, ResidualConvergence, ResidualDecision,
};
use crate::numerics::normalize_component;
use crate::system::{Interaction1C, System2D1C, Trap2D};

fn apply_position_step(
    psi: &mut Array2<Complex<f64>>,
    x: &Array1<f64>,
    y: &Array1<f64>,
    step: f64,
    time: f64,
    v_ext: &Trap2D,
    v_int: &Interaction1C,
) {
    Zip::indexed(psi).par_for_each(|(i, j), psi_ij| {
        let operator = (-step
            * (v_ext((x[i], y[j]), time) + v_int(psi_ij.norm_sqr(), time)))
        .exp();
        *psi_ij *= operator;
    });
}

fn apply_momentum_step(
    psi: &mut Array2<Complex<f64>>,
    operator_x: &Array1<f64>,
    operator_y: &Array1<f64>,
    fft_x: &FftHandler<f64>,
    fft_y: &FftHandler<f64>,
) {
    ndfft_inplace_par(psi, fft_y, 1);
    ndfft_inplace_par(psi, fft_x, 0);

    Zip::indexed(psi.view_mut()).par_for_each(|(i, j), psi_ij| {
        *psi_ij *= operator_x[i] * operator_y[j];
    });

    ndifft_inplace_par(psi, fft_x, 0);
    ndifft_inplace_par(psi, fft_y, 1);
}

fn build_kinetic_operator(
    p: &Array1<f64>,
    step: f64,
    mass_inv: f64,
) -> Array1<f64> {
    Zip::from(p).par_map_collect(|&p| (-0.5 * step * mass_inv * p * p).exp())
}

impl Condensate<System2D1C> {
    pub(crate) fn ground_state_ssf2cpu(
        &mut self,
        mut dt: f64,
        max_iter: usize,
        convergence: Option<ResidualConvergence>,
    ) -> Result<()> {
        let mut kinetic_operator_x = build_kinetic_operator(
            &self.grid.x.mom,
            dt,
            self.comps.c1.mass_inv,
        );
        let mut kinetic_operator_y = build_kinetic_operator(
            &self.grid.y.mom,
            dt,
            self.comps.c1.mass_inv,
        );

        let mut residual_controller = convergence.map(ResidualController::new);

        for iter in 1..=max_iter {
            let midpoint = self.imaginary_time + 0.5 * dt;

            apply_position_step(
                &mut self.comps.c1.psi,
                &self.grid.x.pos,
                &self.grid.y.pos,
                0.5 * dt,
                midpoint,
                &self.comps.c1.v_ext,
                &self.comps.c1.v_int,
            );

            apply_momentum_step(
                &mut self.comps.c1.psi,
                &kinetic_operator_x,
                &kinetic_operator_y,
                &self.grid.x.fft,
                &self.grid.y.fft,
            );

            apply_position_step(
                &mut self.comps.c1.psi,
                &self.grid.x.pos,
                &self.grid.y.pos,
                0.5 * dt,
                midpoint,
                &self.comps.c1.v_ext,
                &self.comps.c1.v_int,
            );

            normalize_component(
                &mut self.comps.c1.psi,
                self.grid.dxdy,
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

            if !controller.should_check(dt) {
                continue;
            }

            let residual = self.residual(self.imaginary_time);

            match controller.observe(residual) {
                ResidualDecision::Continue => {}
                ResidualDecision::Converged => break,
                ResidualDecision::ReduceStep { factor } => {
                    dt *= factor;
                    kinetic_operator_x = build_kinetic_operator(
                        &self.grid.x.mom,
                        dt,
                        self.comps.c1.mass_inv,
                    );
                    kinetic_operator_y = build_kinetic_operator(
                        &self.grid.y.mom,
                        dt,
                        self.comps.c1.mass_inv,
                    );
                }
            }
        }

        Ok(())
    }
}
