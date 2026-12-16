use ndarray::parallel::prelude::*;
use ndarray::{Array1, Zip};
use ndrustfft::{ndfft_inplace_par, ndifft_inplace_par};
use num_complex::Complex;

use crate::condensate::Condensate;
use crate::error::Result;
use crate::numerics::MIN_PAR_LEN;
use crate::system::System1D2C;

impl Condensate<System1D2C> {
    fn apply_position_step_complex_ssf2cpu(&mut self, step: f64, time: f64) {
        let psi1 = &mut self.comps.c1.psi;
        let psi2 = &mut self.comps.c2.psi;
        let x = &self.grid.x.pos;
        let v_ext1 = &self.comps.c1.v_ext;
        let v_ext2 = &self.comps.c2.v_ext;
        let v_int1 = &self.comps.c1.v_int;
        let v_int2 = &self.comps.c2.v_int;

        Zip::from(psi1)
            .and(psi2)
            .and(x)
            .into_par_iter()
            .with_min_len(MIN_PAR_LEN)
            .for_each(|(psi1_i, psi2_i, &x_i)| {
                let densities = (psi1_i.norm_sqr(), psi2_i.norm_sqr());
                let v1 = v_ext1(x_i, time) + v_int1(densities, time);
                let v2 = v_ext2(x_i, time) + v_int2(densities, time);
                *psi1_i *= Complex::from_polar(1.0, -step * v1);
                *psi2_i *= Complex::from_polar(1.0, -step * v2);
            });
    }

    fn apply_momentum_step_complex_ssf2cpu(
        &mut self,
        op1: &Array1<Complex<f64>>,
        op2: &Array1<Complex<f64>>,
    ) {
        let psi1 = &mut self.comps.c1.psi;
        let psi2 = &mut self.comps.c2.psi;
        let fft = &self.grid.x.fft;

        ndfft_inplace_par(psi1, fft, 0);
        ndfft_inplace_par(psi2, fft, 0);

        Zip::from(psi1.view_mut())
            .and(psi2.view_mut())
            .and(op1)
            .and(op2)
            .into_par_iter()
            .with_min_len(MIN_PAR_LEN)
            .for_each(|(psi1_i, psi2_i, &op1, &op2)| {
                *psi1_i *= op1;
                *psi2_i *= op2;
            });

        ndifft_inplace_par(psi2, fft, 0);
        ndifft_inplace_par(psi1, fft, 0);
    }

    pub(crate) fn evolve_ssf2cpu(
        &mut self,
        dt: f64,
        num_iter: usize,
    ) -> Result<()> {
        #[cfg(feature = "cuda")]
        {
            self.sync_cpu()?;
            self.gpu.state.dirty_cpu();
        }

        let mut op1 = Array1::zeros(self.grid.x.mom.len());
        let mut op2 = Array1::zeros(self.grid.x.mom.len());
        let mut op_velocity = None;

        if let Some(monitor) = self.evolve_monitor.as_mut() {
            monitor.start_run()?;
            self.monitor_evolve(0, num_iter, |condensate| {
                condensate.observables_cpu(condensate.real_time)
            })?;
        }

        for iter in 1..=num_iter {
            #[cfg(feature = "cuda")]
            self.gpu.state.dirty_cpu();

            let midpoint = self.real_time + 0.5 * dt;
            let velocity = self
                .frame
                .as_ref()
                .map_or(0.0, |frame| (frame.velocity)(midpoint));
            if op_velocity != Some(velocity) {
                self.build_kinetic_operator_complex_cpu(
                    &mut op1, &mut op2, dt, velocity,
                );
                op_velocity = Some(velocity);
            }

            self.apply_position_step_complex_ssf2cpu(0.5 * dt, midpoint);

            self.apply_momentum_step_complex_ssf2cpu(&op1, &op2);

            self.apply_position_step_complex_ssf2cpu(0.5 * dt, midpoint);

            self.real_time += dt;

            self.monitor_evolve(iter, num_iter, |condensate| {
                condensate.observables_cpu(condensate.real_time)
            })?;
        }

        Ok(())
    }
}
