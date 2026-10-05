use ndarray::{Array1, Zip};
use ndrustfft::{FftHandler, ndfft_inplace_par, ndifft_inplace_par};
use num_complex::Complex;

use crate::condensate::Condensate;
use crate::ground_state::GroundStateMethod;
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

impl Condensate<System1D1C> {
    pub(crate) fn ground_state_ssf2cpu(&mut self) {
        let Some(&GroundStateMethod::SplitStepFourier2Cpu {
            dt,
            max_iter,
            stopping,
        }) = self.ground_state_method.as_ref()
        else {
            panic!("Invariant violated");
        };

        let kinetic_operator =
            Zip::from(&self.grid.px).par_map_collect(|&px| {
                (-0.5 * dt * self.comps.mass_inv * px * px).exp()
            });

        for iter in 1..=max_iter {
            let midpoint = self.imaginary_time + 0.5 * dt;

            apply_position_step(
                &mut self.comps.psi,
                &self.grid.x,
                0.5 * dt,
                midpoint,
                &self.comps.v_ext,
                &self.comps.v_int,
            );

            apply_momentum_step(
                &mut self.comps.psi,
                &kinetic_operator,
                &self.grid.fftx,
            );

            apply_position_step(
                &mut self.comps.psi,
                &self.grid.x,
                0.5 * dt,
                midpoint,
                &self.comps.v_ext,
                &self.comps.v_int,
            );

            normalize_component(
                &mut self.comps.psi,
                self.grid.dx,
                self.comps.normalization,
            );

            self.imaginary_time += dt;

            // TODO: Remove OR implement proper API
            if iter % 50 == 0 {
                println!(
                    "Iteration {iter}/{max_iter}, residual = {}",
                    self.residual(self.imaginary_time)
                );
            }
        }
    }
}
