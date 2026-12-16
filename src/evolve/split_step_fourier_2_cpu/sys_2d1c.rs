use ndarray::parallel::prelude::*;
use ndarray::{Array1, Zip};
use ndrustfft::{ndfft_inplace_par, ndifft_inplace_par};
use num_complex::Complex;

use crate::condensate::Condensate;
use crate::error::Result;
use crate::numerics::MIN_PAR_LEN;
use crate::system::System2D1C;

impl Condensate<System2D1C> {
    fn apply_position_step_complex_ssf2cpu(&mut self, step: f64, time: f64) {
        let psi = &mut self.comps.c1.psi;
        let x = &self.grid.x.pos;
        let y = &self.grid.y.pos;
        let v_ext = &self.comps.c1.v_ext;
        let v_int = &self.comps.c1.v_int;

        Zip::indexed(psi)
            .into_par_iter()
            .with_min_len(MIN_PAR_LEN)
            .for_each(|((i, j), psi_ij)| {
                let v =
                    v_ext((x[i], y[j]), time) + v_int(psi_ij.norm_sqr(), time);
                *psi_ij *= Complex::from_polar(1.0, -step * v);
            });
    }

    fn apply_momentum_step_complex_ssf2cpu(
        &mut self,
        op_x: &Array1<Complex<f64>>,
        op_y: &Array1<Complex<f64>>,
    ) {
        let psi = &mut self.comps.c1.psi;
        let fft_x = &self.grid.x.fft;
        let fft_y = &self.grid.y.fft;

        ndfft_inplace_par(psi, fft_y, 1);
        ndfft_inplace_par(psi, fft_x, 0);

        Zip::indexed(psi.view_mut())
            .into_par_iter()
            .with_min_len(MIN_PAR_LEN)
            .for_each(|((i, j), psi_ij)| {
                *psi_ij *= op_x[i] * op_y[j];
            });

        ndifft_inplace_par(psi, fft_x, 0);
        ndifft_inplace_par(psi, fft_y, 1);
    }

    fn apply_rotating_step_complex_ssf2cpu(
        &mut self,
        step: f64,
        omega: f64,
        reverse: bool,
    ) {
        if reverse {
            self.apply_rotating_step_y_complex_ssf2cpu(step, omega);
            self.apply_rotating_step_x_complex_ssf2cpu(step, omega);
        } else {
            self.apply_rotating_step_x_complex_ssf2cpu(step, omega);
            self.apply_rotating_step_y_complex_ssf2cpu(step, omega);
        }
    }

    fn apply_rotating_step_x_complex_ssf2cpu(&mut self, step: f64, omega: f64) {
        let psi = &mut self.comps.c1.psi;
        let grid = &self.grid;
        let mass_inv = self.comps.c1.mass_inv;

        ndfft_inplace_par(psi, &grid.x.fft, 0);

        Zip::indexed(psi.view_mut())
            .into_par_iter()
            .with_min_len(MIN_PAR_LEN)
            .for_each(|((i, j), psi_ij)| {
                let px = grid.x.mom[i];
                let a = 0.5 * mass_inv * px * px + omega * grid.y.pos[j] * px;
                *psi_ij *= Complex::from_polar(1.0, -step * a);
            });

        ndifft_inplace_par(psi, &grid.x.fft, 0);
    }

    fn apply_rotating_step_y_complex_ssf2cpu(&mut self, step: f64, omega: f64) {
        let psi = &mut self.comps.c1.psi;
        let grid = &self.grid;
        let mass_inv = self.comps.c1.mass_inv;

        ndfft_inplace_par(psi, &grid.y.fft, 1);

        Zip::indexed(psi.view_mut())
            .into_par_iter()
            .with_min_len(MIN_PAR_LEN)
            .for_each(|((i, j), psi_ij)| {
                let py = grid.y.mom[j];
                let b = 0.5 * mass_inv * py * py - omega * grid.x.pos[i] * py;
                *psi_ij *= Complex::from_polar(1.0, -step * b);
            });

        ndifft_inplace_par(psi, &grid.y.fft, 1);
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

        let op = if self.frame.is_none() {
            let mut op_x = Array1::zeros(self.grid.x.mom.len());
            let mut op_y = Array1::zeros(self.grid.y.mom.len());
            self.build_kinetic_operator_complex_cpu((&mut op_x, &mut op_y), dt);
            Some((op_x, op_y))
        } else {
            None
        };

        let num_iter = num_iter
            .saturating_add(usize::from(op.is_none() && (num_iter & 1) != 0));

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
            let cycle_complete = (iter & 1) == 0;

            self.apply_position_step_complex_ssf2cpu(0.5 * dt, midpoint);

            if let Some((op_x, op_y)) = &op {
                self.apply_momentum_step_complex_ssf2cpu(op_x, op_y);
            } else if let Some(frame) = &self.frame {
                let omega = (frame.omega)(midpoint);
                self.apply_rotating_step_complex_ssf2cpu(
                    dt,
                    omega,
                    cycle_complete,
                );
            }

            self.apply_position_step_complex_ssf2cpu(0.5 * dt, midpoint);

            self.real_time += dt;

            self.monitor_evolve(iter, num_iter, |condensate| {
                condensate.observables_cpu(condensate.real_time)
            })?;
        }

        Ok(())
    }
}
