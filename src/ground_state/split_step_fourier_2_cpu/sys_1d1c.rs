use ndarray::{Array1, Zip};
use ndrustfft::{FftHandler, ndfft_inplace_par, ndifft_inplace_par};
use num_complex::Complex;

use crate::condensate::Condensate;
use crate::error::Result;
use crate::ground_state::{
    GroundStateMethod, ResidualController, ResidualDecision,
};
use crate::numerics::normalize_component;
use crate::system::{Interaction1C, System1D1C, Trap1D};

fn apply_position_step(
    psi: &mut Array1<Complex<f64>>,
    x: &Array1<f64>,
    step: f64,
    time: f64,
    v_ext: &Trap1D,
    v_int: &Interaction1C,
) {
    Zip::from(psi).and(x).par_for_each(|psi_i, &x_i| {
        let operator =
            (-step * (v_ext(x_i, time) + v_int(psi_i.norm_sqr(), time))).exp();
        *psi_i *= operator;
    });
}

fn apply_momentum_step(
    psi: &mut Array1<Complex<f64>>,
    operator: &Array1<f64>,
    fft: &FftHandler<f64>,
) {
    ndfft_inplace_par(psi, fft, 0);

    Zip::from(psi.view_mut())
        .and(operator)
        .par_for_each(|psi_i, &operator| {
            *psi_i *= operator;
        });

    ndifft_inplace_par(psi, fft, 0);
}

fn build_kinetic_operator(
    px: &Array1<f64>,
    step: f64,
    mass_inv: f64,
) -> Array1<f64> {
    Zip::from(px)
        .par_map_collect(|&px| (-0.5 * step * mass_inv * px * px).exp())
}

impl Condensate<System1D1C> {
    pub(crate) fn ground_state_ssf2cpu(&mut self) -> Result<()> {
        let Some(&GroundStateMethod::SplitStepFourier2Cpu {
            mut dt,
            max_iter,
            convergence,
        }) = self.ground_state_method.as_ref()
        else {
            panic!("internal invariant violated");
        };

        let mut kinetic_operator =
            build_kinetic_operator(&self.grid.x.mom, dt, self.comps.mass_inv);

        let mut residual_controller = convergence.map(ResidualController::new);

        for iter in 1..=max_iter {
            let midpoint = self.imaginary_time + 0.5 * dt;

            apply_position_step(
                &mut self.comps.psi,
                &self.grid.x.pos,
                0.5 * dt,
                midpoint,
                &self.comps.v_ext,
                &self.comps.v_int,
            );

            apply_momentum_step(
                &mut self.comps.psi,
                &kinetic_operator,
                &self.grid.x.fft,
            );

            apply_position_step(
                &mut self.comps.psi,
                &self.grid.x.pos,
                0.5 * dt,
                midpoint,
                &self.comps.v_ext,
                &self.comps.v_int,
            );

            normalize_component(
                &mut self.comps.psi,
                self.grid.x.spacing,
                self.comps.normalization,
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
                    kinetic_operator = build_kinetic_operator(
                        &self.grid.x.mom,
                        dt,
                        self.comps.mass_inv,
                    );
                }
            }
        }

        Ok(())
    }
}
