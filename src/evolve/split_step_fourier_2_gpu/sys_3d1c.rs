use cudarc::cufft::{FftDirection, sys::double2};
use cudarc::driver::{CudaSlice, PushKernelArg};

use crate::condensate::Condensate;
use crate::error::Result;
use crate::numerics::{
    fft_y_forward_into, fft_y_inverse_transposed_into, fft_z2z_in_place,
};
use crate::system::System3D1C;

impl Condensate<System3D1C> {
    fn apply_position_step_complex_ssf2gpu(
        &mut self,
        step: f64,
        time: f64,
    ) -> Result<()> {
        let kernels = self.gpu.kernels.evolve_ssf2.as_ref().unwrap();

        unsafe {
            let mut launch = self
                .gpu
                .state
                .stream
                .launch_builder(&kernels.apply_position_step);
            launch.arg(&mut self.gpu.comps.c1.psi);
            if let Some(dipolar) = &self.dipolar_interaction {
                launch.arg(&dipolar.workspace_gpu);
            }
            launch
                .arg(&self.gpu.grid.x.pos)
                .arg(&self.gpu.grid.y.pos)
                .arg(&self.gpu.grid.z.pos)
                .arg(&step)
                .arg(&time)
                .arg(&self.grid.y.size_pow)
                .arg(&self.grid.z.size_pow)
                .launch(self.gpu.state.launch_config)?;
        }

        Ok(())
    }

    fn apply_momentum_step_complex_ssf2gpu(
        &mut self,
        operator_x: &CudaSlice<double2>,
        operator_y: &CudaSlice<double2>,
        operator_z: &CudaSlice<double2>,
    ) -> Result<()> {
        let kernels = self.gpu.kernels.evolve_ssf2.as_ref().unwrap();

        fft_z2z_in_place(
            &mut self.gpu.comps.c1.psi,
            &self.gpu.state.stream,
            &self.gpu.grid.fft,
            FftDirection::Forward,
        )?;

        unsafe {
            self.gpu
                .state
                .stream
                .launch_builder(&kernels.apply_momentum_step)
                .arg(&mut self.gpu.comps.c1.psi)
                .arg(operator_x)
                .arg(operator_y)
                .arg(operator_z)
                .arg(&self.grid.y.size_pow)
                .arg(&self.grid.z.size_pow)
                .launch(self.gpu.state.launch_config)?;
        }

        fft_z2z_in_place(
            &mut self.gpu.comps.c1.psi,
            &self.gpu.state.stream,
            &self.gpu.grid.fft,
            FftDirection::Inverse,
        )?;

        Ok(())
    }

    fn apply_rotating_step_complex_ssf2gpu(
        &mut self,
        step: f64,
        omega: (f64, f64, f64),
        reverse: bool,
    ) -> Result<()> {
        if reverse {
            self.apply_rotating_step_z_complex_ssf2gpu(step, omega)?;
            self.apply_rotating_step_y_complex_ssf2gpu(step, omega)?;
            self.apply_rotating_step_x_complex_ssf2gpu(step, omega)?;
        } else {
            self.apply_rotating_step_x_complex_ssf2gpu(step, omega)?;
            self.apply_rotating_step_y_complex_ssf2gpu(step, omega)?;
            self.apply_rotating_step_z_complex_ssf2gpu(step, omega)?;
        }

        Ok(())
    }

    fn apply_rotating_step_x_complex_ssf2gpu(
        &mut self,
        step: f64,
        (_, omega_y, omega_z): (f64, f64, f64),
    ) -> Result<()> {
        let kernels = self.gpu.kernels.rotation_complex.as_ref().unwrap();

        fft_z2z_in_place(
            &mut self.gpu.comps.c1.psi,
            &self.gpu.state.stream,
            &self.gpu.grid.fft_x,
            FftDirection::Forward,
        )?;

        unsafe {
            self.gpu
                .state
                .stream
                .launch_builder(&kernels.apply_rotating_step_x)
                .arg(&mut self.gpu.comps.c1.psi)
                .arg(&self.gpu.grid.x.mom)
                .arg(&self.gpu.grid.y.pos)
                .arg(&self.gpu.grid.z.pos)
                .arg(&step)
                .arg(&omega_y)
                .arg(&omega_z)
                .arg(&self.comps.c1.mass_inv)
                .arg(&self.grid.x.size_inv)
                .arg(&self.grid.y.size_pow)
                .arg(&self.grid.z.size_pow)
                .launch(self.gpu.state.launch_config)?;
        }

        fft_z2z_in_place(
            &mut self.gpu.comps.c1.psi,
            &self.gpu.state.stream,
            &self.gpu.grid.fft_x,
            FftDirection::Inverse,
        )?;

        Ok(())
    }

    fn apply_rotating_step_y_complex_ssf2gpu(
        &mut self,
        step: f64,
        (omega_x, _, omega_z): (f64, f64, f64),
    ) -> Result<()> {
        let kernels = self.gpu.kernels.rotation_complex.as_ref().unwrap();

        fft_y_forward_into(
            &self.gpu.comps.c1.psi,
            &mut self.gpu.comps.workspace_2,
            &self.gpu.state.stream,
            &self.gpu.grid,
            &self.gpu.kernels.transpose_yz,
        )?;

        unsafe {
            self.gpu
                .state
                .stream
                .launch_builder(&kernels.apply_rotating_step_y)
                .arg(&mut self.gpu.comps.workspace_2)
                .arg(&self.gpu.grid.x.pos)
                .arg(&self.gpu.grid.y.mom)
                .arg(&self.gpu.grid.z.pos)
                .arg(&step)
                .arg(&omega_x)
                .arg(&omega_z)
                .arg(&self.comps.c1.mass_inv)
                .arg(&self.grid.y.size_inv)
                .arg(&self.grid.y.size_pow)
                .arg(&self.grid.z.size_pow)
                .launch(self.gpu.state.launch_config)?;
        }

        fft_y_inverse_transposed_into(
            &mut self.gpu.comps.workspace_2,
            &mut self.gpu.comps.c1.psi,
            &self.gpu.state.stream,
            &self.gpu.grid,
            &self.gpu.kernels.transpose_yz,
        )?;

        Ok(())
    }

    fn apply_rotating_step_z_complex_ssf2gpu(
        &mut self,
        step: f64,
        (omega_x, omega_y, _): (f64, f64, f64),
    ) -> Result<()> {
        let kernels = self.gpu.kernels.rotation_complex.as_ref().unwrap();

        fft_z2z_in_place(
            &mut self.gpu.comps.c1.psi,
            &self.gpu.state.stream,
            &self.gpu.grid.fft_z,
            FftDirection::Forward,
        )?;

        unsafe {
            self.gpu
                .state
                .stream
                .launch_builder(&kernels.apply_rotating_step_z)
                .arg(&mut self.gpu.comps.c1.psi)
                .arg(&self.gpu.grid.x.pos)
                .arg(&self.gpu.grid.y.pos)
                .arg(&self.gpu.grid.z.mom)
                .arg(&step)
                .arg(&omega_x)
                .arg(&omega_y)
                .arg(&self.comps.c1.mass_inv)
                .arg(&self.grid.z.size_inv)
                .arg(&self.grid.y.size_pow)
                .arg(&self.grid.z.size_pow)
                .launch(self.gpu.state.launch_config)?;
        }

        fft_z2z_in_place(
            &mut self.gpu.comps.c1.psi,
            &self.gpu.state.stream,
            &self.gpu.grid.fft_z,
            FftDirection::Inverse,
        )?;

        Ok(())
    }

    pub(crate) fn evolve_ssf2gpu(
        &mut self,
        dt: f64,
        num_iter: usize,
    ) -> Result<()> {
        self.sync_gpu()?;
        self.gpu.state.dirty_gpu();

        self.ensure_evolve_ssf2_kernels()?;

        let kinetic_operators = if self.frame.is_none() {
            let mut operator_x = self
                .gpu
                .state
                .stream
                .alloc_zeros::<double2>(self.gpu.grid.x.mom.len())?;
            let mut operator_y = self
                .gpu
                .state
                .stream
                .alloc_zeros::<double2>(self.gpu.grid.y.mom.len())?;
            let mut operator_z = self
                .gpu
                .state
                .stream
                .alloc_zeros::<double2>(self.gpu.grid.z.mom.len())?;
            self.build_kinetic_operator_complex_gpu(
                (&mut operator_x, &mut operator_y, &mut operator_z),
                dt,
            )?;

            Some((operator_x, operator_y, operator_z))
        } else {
            None
        };

        let num_iter = num_iter.saturating_add(usize::from(
            kinetic_operators.is_none() && (num_iter & 1) != 0,
        ));

        if let Some(monitor) = self.evolve_monitor.as_mut() {
            monitor.start_run();
            self.monitor_evolve(0, num_iter, |condensate| {
                condensate.observables_gpu(condensate.real_time)
            })?;
        }

        for iter in 1..=num_iter {
            let midpoint = self.real_time + 0.5 * dt;
            let cycle_complete = (iter & 1) == 0;

            self.update_dipolar_potential_gpu(midpoint)?;
            self.apply_position_step_complex_ssf2gpu(0.5 * dt, midpoint)?;

            if let Some((operator_x, operator_y, operator_z)) =
                &kinetic_operators
            {
                self.apply_momentum_step_complex_ssf2gpu(
                    operator_x, operator_y, operator_z,
                )?;
            } else if let Some(frame) = &self.frame {
                let omega = (frame.omega)(midpoint);
                self.apply_rotating_step_complex_ssf2gpu(
                    dt,
                    omega,
                    cycle_complete,
                )?;
            }

            self.update_dipolar_potential_gpu(midpoint)?;
            self.apply_position_step_complex_ssf2gpu(0.5 * dt, midpoint)?;

            self.real_time += dt;

            self.monitor_evolve(iter, num_iter, |condensate| {
                condensate.observables_gpu(condensate.real_time)
            })?;
        }

        Ok(())
    }
}
