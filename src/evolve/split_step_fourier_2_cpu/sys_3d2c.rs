use ndarray::{Array1, Zip};
use ndrustfft::{ndfft_inplace_par, ndifft_inplace_par};
use num_complex::Complex;

use crate::condensate::Condensate;
use crate::error::Result;
use crate::system::System3D2C;

impl Condensate<System3D2C> {
    fn apply_position_step_complex_ssf2cpu(&mut self, step: f64, time: f64) {
        let psi1 = &mut self.comps.c1.psi;
        let psi2 = &mut self.comps.c2.psi;
        let x = &self.grid.x.pos;
        let y = &self.grid.y.pos;
        let z = &self.grid.z.pos;
        let v_ext1 = &self.comps.c1.v_ext;
        let v_ext2 = &self.comps.c2.v_ext;
        let v_int1 = &self.comps.c1.v_int;
        let v_int2 = &self.comps.c2.v_int;

        Zip::indexed(psi1).and(psi2).par_for_each(
            |(i, j, k), psi1_ijk, psi2_ijk| {
                let densities = (psi1_ijk.norm_sqr(), psi2_ijk.norm_sqr());
                let pos = (x[i], y[j], z[k]);
                let v1 = v_ext1(pos, time) + v_int1(densities, time);
                let v2 = v_ext2(pos, time) + v_int2(densities, time);
                *psi1_ijk *= Complex::from_polar(1.0, -step * v1);
                *psi2_ijk *= Complex::from_polar(1.0, -step * v2);
            },
        );
    }

    fn apply_momentum_step_complex_ssf2cpu(
        &mut self,
        operator1_x: &Array1<Complex<f64>>,
        operator1_y: &Array1<Complex<f64>>,
        operator1_z: &Array1<Complex<f64>>,
        operator2_x: &Array1<Complex<f64>>,
        operator2_y: &Array1<Complex<f64>>,
        operator2_z: &Array1<Complex<f64>>,
    ) {
        let psi1 = &mut self.comps.c1.psi;
        let psi2 = &mut self.comps.c2.psi;
        let fft_x = &self.grid.x.fft;
        let fft_y = &self.grid.y.fft;
        let fft_z = &self.grid.z.fft;

        ndfft_inplace_par(psi1, fft_z, 2);
        ndfft_inplace_par(psi1, fft_y, 1);
        ndfft_inplace_par(psi1, fft_x, 0);
        ndfft_inplace_par(psi2, fft_z, 2);
        ndfft_inplace_par(psi2, fft_y, 1);
        ndfft_inplace_par(psi2, fft_x, 0);

        Zip::indexed(psi1.view_mut())
            .and(psi2.view_mut())
            .par_for_each(|(i, j, k), psi1_ijk, psi2_ijk| {
                *psi1_ijk *= operator1_x[i] * operator1_y[j] * operator1_z[k];
                *psi2_ijk *= operator2_x[i] * operator2_y[j] * operator2_z[k];
            });

        ndifft_inplace_par(psi2, fft_x, 0);
        ndifft_inplace_par(psi2, fft_y, 1);
        ndifft_inplace_par(psi2, fft_z, 2);
        ndifft_inplace_par(psi1, fft_x, 0);
        ndifft_inplace_par(psi1, fft_y, 1);
        ndifft_inplace_par(psi1, fft_z, 2);
    }

    fn apply_rotating_step_complex_ssf2cpu(
        &mut self,
        step: f64,
        omega: (f64, f64, f64),
        reverse: bool,
    ) {
        if reverse {
            self.apply_rotating_step_z_complex_ssf2cpu(step, omega);
            self.apply_rotating_step_y_complex_ssf2cpu(step, omega);
            self.apply_rotating_step_x_complex_ssf2cpu(step, omega);
        } else {
            self.apply_rotating_step_x_complex_ssf2cpu(step, omega);
            self.apply_rotating_step_y_complex_ssf2cpu(step, omega);
            self.apply_rotating_step_z_complex_ssf2cpu(step, omega);
        }
    }

    fn apply_rotating_step_x_complex_ssf2cpu(
        &mut self,
        step: f64,
        (_, omega_y, omega_z): (f64, f64, f64),
    ) {
        let psi1 = &mut self.comps.c1.psi;
        let psi2 = &mut self.comps.c2.psi;
        let grid = &self.grid;
        let mass_inv1 = self.comps.c1.mass_inv;
        let mass_inv2 = self.comps.c2.mass_inv;

        ndfft_inplace_par(psi1, &grid.x.fft, 0);
        ndfft_inplace_par(psi2, &grid.x.fft, 0);

        Zip::indexed(psi1.view_mut())
            .and(psi2.view_mut())
            .par_for_each(|(i, j, k), psi1_ijk, psi2_ijk| {
                let px = grid.x.mom[i];
                let rotation =
                    (omega_z * grid.y.pos[j] - omega_y * grid.z.pos[k]) * px;
                let a1 = 0.5 * mass_inv1 * px * px + rotation;
                let a2 = 0.5 * mass_inv2 * px * px + rotation;
                *psi1_ijk *= Complex::from_polar(1.0, -step * a1);
                *psi2_ijk *= Complex::from_polar(1.0, -step * a2);
            });

        ndifft_inplace_par(psi2, &grid.x.fft, 0);
        ndifft_inplace_par(psi1, &grid.x.fft, 0);
    }

    fn apply_rotating_step_y_complex_ssf2cpu(
        &mut self,
        step: f64,
        (omega_x, _, omega_z): (f64, f64, f64),
    ) {
        let psi1 = &mut self.comps.c1.psi;
        let psi2 = &mut self.comps.c2.psi;
        let grid = &self.grid;
        let mass_inv1 = self.comps.c1.mass_inv;
        let mass_inv2 = self.comps.c2.mass_inv;

        ndfft_inplace_par(psi1, &grid.y.fft, 1);
        ndfft_inplace_par(psi2, &grid.y.fft, 1);

        Zip::indexed(psi1.view_mut())
            .and(psi2.view_mut())
            .par_for_each(|(i, j, k), psi1_ijk, psi2_ijk| {
                let py = grid.y.mom[j];
                let rotation =
                    (omega_x * grid.z.pos[k] - omega_z * grid.x.pos[i]) * py;
                let b1 = 0.5 * mass_inv1 * py * py + rotation;
                let b2 = 0.5 * mass_inv2 * py * py + rotation;
                *psi1_ijk *= Complex::from_polar(1.0, -step * b1);
                *psi2_ijk *= Complex::from_polar(1.0, -step * b2);
            });

        ndifft_inplace_par(psi2, &grid.y.fft, 1);
        ndifft_inplace_par(psi1, &grid.y.fft, 1);
    }

    fn apply_rotating_step_z_complex_ssf2cpu(
        &mut self,
        step: f64,
        (omega_x, omega_y, _): (f64, f64, f64),
    ) {
        let psi1 = &mut self.comps.c1.psi;
        let psi2 = &mut self.comps.c2.psi;
        let grid = &self.grid;
        let mass_inv1 = self.comps.c1.mass_inv;
        let mass_inv2 = self.comps.c2.mass_inv;

        ndfft_inplace_par(psi1, &grid.z.fft, 2);
        ndfft_inplace_par(psi2, &grid.z.fft, 2);

        Zip::indexed(psi1.view_mut())
            .and(psi2.view_mut())
            .par_for_each(|(i, j, k), psi1_ijk, psi2_ijk| {
                let pz = grid.z.mom[k];
                let rotation =
                    (omega_y * grid.x.pos[i] - omega_x * grid.y.pos[j]) * pz;
                let c1 = 0.5 * mass_inv1 * pz * pz + rotation;
                let c2 = 0.5 * mass_inv2 * pz * pz + rotation;
                *psi1_ijk *= Complex::from_polar(1.0, -step * c1);
                *psi2_ijk *= Complex::from_polar(1.0, -step * c2);
            });

        ndifft_inplace_par(psi2, &grid.z.fft, 2);
        ndifft_inplace_par(psi1, &grid.z.fft, 2);
    }

    pub(crate) fn evolve_ssf2cpu(
        &mut self,
        dt: f64,
        num_iter: usize,
    ) -> Result<()> {
        #[cfg(feature = "cuda")]
        self.sync_cpu()?;
        #[cfg(feature = "cuda")]
        self.gpu.state.dirty_cpu();

        let kinetic_operators = if self.frame.is_none() {
            let mut operator1_x = Array1::zeros(self.grid.x.mom.len());
            let mut operator1_y = Array1::zeros(self.grid.y.mom.len());
            let mut operator1_z = Array1::zeros(self.grid.z.mom.len());
            let mut operator2_x = Array1::zeros(self.grid.x.mom.len());
            let mut operator2_y = Array1::zeros(self.grid.y.mom.len());
            let mut operator2_z = Array1::zeros(self.grid.z.mom.len());
            self.build_kinetic_operator_complex_cpu(
                (&mut operator1_x, &mut operator1_y, &mut operator1_z),
                (&mut operator2_x, &mut operator2_y, &mut operator2_z),
                dt,
            );

            Some((
                operator1_x,
                operator1_y,
                operator1_z,
                operator2_x,
                operator2_y,
                operator2_z,
            ))
        } else {
            None
        };

        let num_iter = num_iter.saturating_add(usize::from(
            kinetic_operators.is_none() && (num_iter & 1) != 0,
        ));

        if let Some(monitor) = self.evolve_monitor.as_mut() {
            monitor.start_run();
            self.monitor_evolve(0, num_iter, |condensate| {
                Ok(condensate.observables_cpu(condensate.real_time))
            })?;
        }

        for iter in 1..=num_iter {
            let midpoint = self.real_time + 0.5 * dt;
            let cycle_complete = (iter & 1) == 0;

            self.apply_position_step_complex_ssf2cpu(0.5 * dt, midpoint);

            if let Some((
                operator1_x,
                operator1_y,
                operator1_z,
                operator2_x,
                operator2_y,
                operator2_z,
            )) = &kinetic_operators
            {
                self.apply_momentum_step_complex_ssf2cpu(
                    operator1_x,
                    operator1_y,
                    operator1_z,
                    operator2_x,
                    operator2_y,
                    operator2_z,
                );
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
                Ok(condensate.observables_cpu(condensate.real_time))
            })?;
        }

        Ok(())
    }
}
