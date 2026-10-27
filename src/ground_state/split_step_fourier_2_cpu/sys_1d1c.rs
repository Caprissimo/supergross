use ndarray::{Array1, Zip};
use ndrustfft::{FftHandler, ndfft_inplace_par, ndifft_inplace_par};
use num_complex::Complex;

use crate::condensate::Condensate;
use crate::error::Result;
use crate::ground_state::{
    ConvergenceStatus, ResidualController, ResidualConvergence,
    ResidualDecision,
};
use crate::numerics::normalize_component;
use crate::operators::cpu::build_kinetic_operator_1d;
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
        let v = v_ext(x_i, time) + v_int(psi_i.norm_sqr(), time);
        *psi_i *= (-step * v).exp();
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
            self.grid.x.spacing,
            self.comps.c1.normalization,
        )?;

        let mut kinetic_operator = Array1::zeros(self.grid.x.mom.len());
        build_kinetic_operator_1d(
            &self.grid.x.mom,
            &mut kinetic_operator,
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
                0.5 * dt,
                midpoint,
                &self.comps.c1.v_ext,
                &self.comps.c1.v_int,
            );

            apply_momentum_step(
                &mut self.comps.c1.psi,
                &kinetic_operator,
                &self.grid.x.fft,
            );

            apply_position_step(
                &mut self.comps.c1.psi,
                &self.grid.x.pos,
                0.5 * dt,
                midpoint,
                &self.comps.c1.v_ext,
                &self.comps.c1.v_int,
            );

            normalize_component(
                &mut self.comps.c1.psi,
                self.grid.x.spacing,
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
                    build_kinetic_operator_1d(
                        &self.grid.x.mom,
                        &mut kinetic_operator,
                        dt,
                        self.comps.c1.mass_inv,
                    );
                }
            }
        }

        Ok(status)
    }
}
