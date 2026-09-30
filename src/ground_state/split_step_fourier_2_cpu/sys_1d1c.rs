use ndarray::Zip;
use ndrustfft::{ndfft_inplace_par, ndifft_inplace_par};

use crate::condensate::Condensate;
use crate::ground_state::GroundStateMethod;
use crate::numerics::normalize_component;
use crate::system::System1D1C;

impl Condensate<System1D1C> {
    pub(crate) fn ground_state_ssf2cpu(&mut self) {
        let Some(&GroundStateMethod::SplitStepFourier2Cpu { dt, max_iter }) =
            self.ground_state_method.as_ref()
        else {
            panic!("Invariant violated");
        };

        let dx = self.grid.dx;
        let x = &self.grid.x;
        let px = &self.grid.px;
        let fftx = &self.grid.fftx;

        let mut psi = &mut self.comps.psi;
        let norm = self.comps.norm;
        let mass_inv = 1.0 / self.comps.mass;
        let v_ext = &self.comps.v_ext;
        let v_int = &self.comps.v_int;

        for iter in 1..=max_iter {
            // TODO: Break out and refactor
            Zip::from(&mut *psi).and(x).par_for_each(|psi_i, &x_i| {
                let op = (-0.5
                    * dt
                    * (v_ext(x_i, 0.0) + v_int(psi_i.norm_sqr(), 0.0)))
                .exp();
                *psi_i *= op;
            });

            ndfft_inplace_par(&mut psi, &fftx, 0);
            Zip::from(&mut *psi).and(px).par_for_each(|psi_i, &p_i| {
                let op = (-0.5 * dt * mass_inv * p_i * p_i).exp();
                *psi_i *= op;
            });
            ndifft_inplace_par(&mut psi, &fftx, 0);

            Zip::from(&mut *psi).and(x).par_for_each(|psi_i, &x_i| {
                let op = (-0.5
                    * dt
                    * (v_ext(x_i, 0.0) + v_int(psi_i.norm_sqr(), 0.0)))
                .exp();
                *psi_i *= op;
            });

            normalize_component(&mut psi, dx, norm);

            // TODO: Remove OR implement proper API
            if iter % 1000 == 0 {
                println!("Iteration {iter}/{max_iter}");
            }
        }
    }
}
