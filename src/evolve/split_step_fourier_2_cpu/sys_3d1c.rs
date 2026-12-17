use ndarray::parallel::prelude::*;
use ndarray::{Array1, Zip};
use ndrustfft::{ndfft_inplace_par, ndifft_inplace_par};
use num_complex::Complex;

use crate::condensate::Condensate;
use crate::error::Result;
use crate::numerics::MIN_PAR_LEN;
use crate::operators::cpu::{RotatingOperator3D, apply_rotating_step_3d};
use crate::system::System3D1C;

impl Condensate<System3D1C> {
    fn apply_position_step_complex_ssf2cpu(&mut self, step: f64, time: f64) {
        let psi = &mut self.comps.c1.psi;
        let x = &self.grid.x.pos;
        let y = &self.grid.y.pos;
        let z = &self.grid.z.pos;
        let v_ext = &self.comps.c1.v_ext;
        let v_int = &self.comps.c1.v_int;

        if self.dipolar_interaction.is_some() {
            let phi = self.workspace.cpu2.as_ref().unwrap();
            Zip::indexed(psi)
                .and(phi)
                .into_par_iter()
                .with_min_len(MIN_PAR_LEN)
                .for_each(|((i, j, k), psi_ijk, phi_ijk)| {
                    let v = v_ext((x[i], y[j], z[k]), time)
                        + v_int(psi_ijk.norm_sqr(), time)
                        + phi_ijk.re;
                    *psi_ijk *= Complex::from_polar(1.0, -step * v);
                });
        } else {
            Zip::indexed(psi)
                .into_par_iter()
                .with_min_len(MIN_PAR_LEN)
                .for_each(|((i, j, k), psi_ijk)| {
                    let v = v_ext((x[i], y[j], z[k]), time)
                        + v_int(psi_ijk.norm_sqr(), time);
                    *psi_ijk *= Complex::from_polar(1.0, -step * v);
                });
        }
    }

    fn apply_momentum_step_complex_ssf2cpu(
        &mut self,
        op_x: &Array1<Complex<f64>>,
        op_y: &Array1<Complex<f64>>,
        op_z: &Array1<Complex<f64>>,
    ) {
        let psi = &mut self.comps.c1.psi;
        let fft_x = &self.grid.x.fft;
        let fft_y = &self.grid.y.fft;
        let fft_z = &self.grid.z.fft;

        ndfft_inplace_par(psi, fft_z, 2);
        ndfft_inplace_par(psi, fft_y, 1);
        ndfft_inplace_par(psi, fft_x, 0);

        Zip::indexed(psi.view_mut())
            .into_par_iter()
            .with_min_len(MIN_PAR_LEN)
            .for_each(|((i, j, k), psi_ijk)| {
                *psi_ijk *= op_x[i] * op_y[j] * op_z[k];
            });

        ndifft_inplace_par(psi, fft_x, 0);
        ndifft_inplace_par(psi, fft_y, 1);
        ndifft_inplace_par(psi, fft_z, 2);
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
            let mut op_x = Array1::zeros(self.grid.x.mom.len());
            let mut op_y = Array1::zeros(self.grid.y.mom.len());
            let mut op_z = Array1::zeros(self.grid.z.mom.len());
            self.build_kinetic_operator_complex_cpu(
                (&mut op_x, &mut op_y, &mut op_z),
                dt,
            );
            Some((op_x, op_y, op_z))
        } else {
            None
        };

        let mut op_rotating = op_kinetic
            .is_none()
            .then(|| RotatingOperator3D::new(&self.grid));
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

            self.update_dipolar_potential_cpu(midpoint)?;
            self.apply_position_step_complex_ssf2cpu(0.5 * dt, midpoint);

            if let Some((op_x, op_y, op_z)) = &op_kinetic {
                self.apply_momentum_step_complex_ssf2cpu(op_x, op_y, op_z);
            } else if let (Some(frame), Some(op)) =
                (&self.frame, &mut op_rotating)
            {
                let omega = (frame.omega)(midpoint);
                if op_omega != Some(omega) {
                    self.build_rotating_operator_complex_cpu(
                        op, dt, omega, op_omega,
                    );
                    op_omega = Some(omega);
                }

                apply_rotating_step_3d(
                    &mut self.comps.c1.psi,
                    &self.grid,
                    op,
                    cycle_complete,
                );
            }

            self.update_dipolar_potential_cpu(midpoint)?;
            self.apply_position_step_complex_ssf2cpu(0.5 * dt, midpoint);

            self.real_time += dt;

            self.monitor_evolve(iter, num_iter, |condensate| {
                condensate.observables_cpu(condensate.real_time)
            })?;
        }

        Ok(())
    }
}
