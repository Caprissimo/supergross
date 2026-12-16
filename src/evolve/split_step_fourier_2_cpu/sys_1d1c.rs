use ndarray::parallel::prelude::*;
use ndarray::{Array1, Zip};
use ndrustfft::{ndfft_inplace_par, ndifft_inplace_par};
use num_complex::Complex;

use crate::condensate::Condensate;
use crate::error::Result;
use crate::numerics::MIN_PAR_LEN;
use crate::system::System1D1C;

impl Condensate<System1D1C> {
    fn apply_position_step_complex_ssf2cpu(&mut self, step: f64, time: f64) {
        let psi = &mut self.comps.c1.psi;
        let x = &self.grid.x.pos;
        let v_ext = &self.comps.c1.v_ext;
        let v_int = &self.comps.c1.v_int;

        Zip::from(psi)
            .and(x)
            .into_par_iter()
            .with_min_len(MIN_PAR_LEN)
            .for_each(|(psi_i, &x_i)| {
                let v = v_ext(x_i, time) + v_int(psi_i.norm_sqr(), time);
                *psi_i *= Complex::from_polar(1.0, -step * v);
            });
    }

    fn apply_momentum_step_complex_ssf2cpu(
        &mut self,
        op: &Array1<Complex<f64>>,
    ) {
        let psi = &mut self.comps.c1.psi;
        let fft = &self.grid.x.fft;

        ndfft_inplace_par(psi, fft, 0);

        Zip::from(psi.view_mut())
            .and(op)
            .into_par_iter()
            .with_min_len(MIN_PAR_LEN)
            .for_each(|(psi_i, &op)| {
                *psi_i *= op;
            });

        ndifft_inplace_par(psi, fft, 0);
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

        let mut op = Array1::zeros(self.grid.x.mom.len());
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
                self.build_kinetic_operator_complex_cpu(&mut op, dt, velocity);
                op_velocity = Some(velocity);
            }

            self.apply_position_step_complex_ssf2cpu(0.5 * dt, midpoint);

            self.apply_momentum_step_complex_ssf2cpu(&op);

            self.apply_position_step_complex_ssf2cpu(0.5 * dt, midpoint);

            self.real_time += dt;

            self.monitor_evolve(iter, num_iter, |condensate| {
                condensate.observables_cpu(condensate.real_time)
            })?;
        }

        Ok(())
    }
}
