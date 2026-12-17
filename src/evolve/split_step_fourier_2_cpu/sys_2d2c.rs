use ndarray::parallel::prelude::*;
use ndarray::{Array1, Array2, Zip};
use ndrustfft::{ndfft_inplace_par, ndifft_inplace_par};
use num_complex::Complex;

use crate::condensate::Condensate;
use crate::error::Result;
use crate::numerics::MIN_PAR_LEN;
use crate::operators::cpu::apply_rotating_step_2d;
use crate::system::System2D2C;

impl Condensate<System2D2C> {
    fn apply_position_step_complex_ssf2cpu(&mut self, step: f64, time: f64) {
        let psi1 = &mut self.comps.c1.psi;
        let psi2 = &mut self.comps.c2.psi;
        let x = &self.grid.x.pos;
        let y = &self.grid.y.pos;
        let v_ext1 = &self.comps.c1.v_ext;
        let v_ext2 = &self.comps.c2.v_ext;
        let v_int1 = &self.comps.c1.v_int;
        let v_int2 = &self.comps.c2.v_int;

        Zip::indexed(psi1)
            .and(psi2)
            .into_par_iter()
            .with_min_len(MIN_PAR_LEN)
            .for_each(|((i, j), psi1_ij, psi2_ij)| {
                let densities = (psi1_ij.norm_sqr(), psi2_ij.norm_sqr());
                let pos = (x[i], y[j]);
                let v1 = v_ext1(pos, time) + v_int1(densities, time);
                let v2 = v_ext2(pos, time) + v_int2(densities, time);
                *psi1_ij *= Complex::from_polar(1.0, -step * v1);
                *psi2_ij *= Complex::from_polar(1.0, -step * v2);
            });
    }

    fn apply_momentum_step_complex_ssf2cpu(
        &mut self,
        op1_x: &Array1<Complex<f64>>,
        op1_y: &Array1<Complex<f64>>,
        op2_x: &Array1<Complex<f64>>,
        op2_y: &Array1<Complex<f64>>,
    ) {
        let psi1 = &mut self.comps.c1.psi;
        let psi2 = &mut self.comps.c2.psi;
        let fft_x = &self.grid.x.fft;
        let fft_y = &self.grid.y.fft;

        ndfft_inplace_par(psi1, fft_y, 1);
        ndfft_inplace_par(psi1, fft_x, 0);
        ndfft_inplace_par(psi2, fft_y, 1);
        ndfft_inplace_par(psi2, fft_x, 0);

        Zip::indexed(psi1.view_mut())
            .and(psi2.view_mut())
            .into_par_iter()
            .with_min_len(MIN_PAR_LEN)
            .for_each(|((i, j), psi1_ij, psi2_ij)| {
                *psi1_ij *= op1_x[i] * op1_y[j];
                *psi2_ij *= op2_x[i] * op2_y[j];
            });

        ndifft_inplace_par(psi2, fft_x, 0);
        ndifft_inplace_par(psi2, fft_y, 1);
        ndifft_inplace_par(psi1, fft_x, 0);
        ndifft_inplace_par(psi1, fft_y, 1);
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

        let op_kinetic = if self.frame.is_none() {
            let mut op1_x = Array1::zeros(self.grid.x.mom.len());
            let mut op1_y = Array1::zeros(self.grid.y.mom.len());
            let mut op2_x = Array1::zeros(self.grid.x.mom.len());
            let mut op2_y = Array1::zeros(self.grid.y.mom.len());
            self.build_kinetic_operator_complex_cpu(
                (&mut op1_x, &mut op1_y),
                (&mut op2_x, &mut op2_y),
                dt,
            );
            Some((op1_x, op1_y, op2_x, op2_y))
        } else {
            None
        };

        let mut op_rotating = op_kinetic.is_none().then(|| {
            let shape = self.comps.c1.psi.raw_dim();
            (
                Array2::zeros(shape),
                Array2::zeros(shape),
                Array2::zeros(shape),
                Array2::zeros(shape),
            )
        });
        let mut op_omega = None;

        let num_iter = num_iter.saturating_add(usize::from(
            op_kinetic.is_none() && (num_iter & 1) != 0,
        ));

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

            if let Some((op1_x, op1_y, op2_x, op2_y)) = &op_kinetic {
                self.apply_momentum_step_complex_ssf2cpu(
                    op1_x, op1_y, op2_x, op2_y,
                );
            } else if let (Some(frame), Some((op1_x, op1_y, op2_x, op2_y))) =
                (&self.frame, &mut op_rotating)
            {
                let omega = (frame.omega)(midpoint);
                if op_omega != Some(omega) {
                    self.build_rotating_operator_complex_cpu(
                        (op1_x, op1_y),
                        (op2_x, op2_y),
                        dt,
                        omega,
                    );
                    op_omega = Some(omega);
                }

                apply_rotating_step_2d(
                    &mut self.comps.c1.psi,
                    &self.grid,
                    op1_x,
                    op1_y,
                    cycle_complete,
                );
                apply_rotating_step_2d(
                    &mut self.comps.c2.psi,
                    &self.grid,
                    op2_x,
                    op2_y,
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
