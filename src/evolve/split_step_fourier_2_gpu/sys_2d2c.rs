use cudarc::cufft::{FftDirection, sys::double2};
use cudarc::driver::{CudaSlice, PushKernelArg};

use crate::condensate::Condensate;
use crate::error::Result;
use crate::numerics::fft_z2z_in_place;
use crate::system::System2D2C;

impl Condensate<System2D2C> {
    fn apply_position_step_complex_ssf2gpu(
        &mut self,
        step: f64,
        time: f64,
    ) -> Result<()> {
        let kernels = self.gpu.kernels.evolve_ssf2.as_ref().unwrap();

        unsafe {
            self.gpu
                .state
                .stream
                .launch_builder(&kernels.apply_position_step)
                .arg(&mut self.gpu.comps.c1.psi)
                .arg(&mut self.gpu.comps.c2.psi)
                .arg(&self.gpu.grid.x.pos)
                .arg(&self.gpu.grid.y.pos)
                .arg(&step)
                .arg(&time)
                .arg(&self.grid.y.size_pow)
                .launch(self.gpu.state.launch_config)?;
        }

        Ok(())
    }

    fn apply_momentum_step_complex_ssf2gpu(
        &mut self,
        op1_x: &CudaSlice<double2>,
        op1_y: &CudaSlice<double2>,
        op2_x: &CudaSlice<double2>,
        op2_y: &CudaSlice<double2>,
    ) -> Result<()> {
        let kernels = self.gpu.kernels.evolve_ssf2.as_ref().unwrap();

        fft_z2z_in_place(
            &mut self.gpu.comps.c1.psi,
            &self.gpu.state.stream,
            &self.gpu.grid.fft,
            FftDirection::Forward,
        )?;
        fft_z2z_in_place(
            &mut self.gpu.comps.c2.psi,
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
                .arg(&mut self.gpu.comps.c2.psi)
                .arg(op1_x)
                .arg(op1_y)
                .arg(op2_x)
                .arg(op2_y)
                .arg(&self.grid.y.size_pow)
                .launch(self.gpu.state.launch_config)?;
        }

        fft_z2z_in_place(
            &mut self.gpu.comps.c2.psi,
            &self.gpu.state.stream,
            &self.gpu.grid.fft,
            FftDirection::Inverse,
        )?;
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
        omega: f64,
        reverse: bool,
    ) -> Result<()> {
        if reverse {
            self.apply_rotating_step_y_complex_ssf2gpu(step, omega)?;
            self.apply_rotating_step_x_complex_ssf2gpu(step, omega)?;
        } else {
            self.apply_rotating_step_x_complex_ssf2gpu(step, omega)?;
            self.apply_rotating_step_y_complex_ssf2gpu(step, omega)?;
        }

        Ok(())
    }

    fn apply_rotating_step_x_complex_ssf2gpu(
        &mut self,
        step: f64,
        omega: f64,
    ) -> Result<()> {
        let kernels = self.gpu.kernels.rotation_complex.as_ref().unwrap();

        fft_z2z_in_place(
            &mut self.gpu.comps.c1.psi,
            &self.gpu.state.stream,
            &self.gpu.grid.fft_x,
            FftDirection::Forward,
        )?;
        fft_z2z_in_place(
            &mut self.gpu.comps.c2.psi,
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
                .arg(&mut self.gpu.comps.c2.psi)
                .arg(&self.gpu.grid.x.mom)
                .arg(&self.gpu.grid.y.pos)
                .arg(&step)
                .arg(&omega)
                .arg(&self.comps.c1.mass_inv)
                .arg(&self.comps.c2.mass_inv)
                .arg(&self.grid.x.size_inv)
                .arg(&self.grid.y.size_pow)
                .launch(self.gpu.state.launch_config)?;
        }

        fft_z2z_in_place(
            &mut self.gpu.comps.c2.psi,
            &self.gpu.state.stream,
            &self.gpu.grid.fft_x,
            FftDirection::Inverse,
        )?;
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
        omega: f64,
    ) -> Result<()> {
        let kernels = self.gpu.kernels.rotation_complex.as_ref().unwrap();

        fft_z2z_in_place(
            &mut self.gpu.comps.c1.psi,
            &self.gpu.state.stream,
            &self.gpu.grid.fft_y,
            FftDirection::Forward,
        )?;
        fft_z2z_in_place(
            &mut self.gpu.comps.c2.psi,
            &self.gpu.state.stream,
            &self.gpu.grid.fft_y,
            FftDirection::Forward,
        )?;

        unsafe {
            self.gpu
                .state
                .stream
                .launch_builder(&kernels.apply_rotating_step_y)
                .arg(&mut self.gpu.comps.c1.psi)
                .arg(&mut self.gpu.comps.c2.psi)
                .arg(&self.gpu.grid.x.pos)
                .arg(&self.gpu.grid.y.mom)
                .arg(&step)
                .arg(&omega)
                .arg(&self.comps.c1.mass_inv)
                .arg(&self.comps.c2.mass_inv)
                .arg(&self.grid.y.size_inv)
                .arg(&self.grid.y.size_pow)
                .launch(self.gpu.state.launch_config)?;
        }

        fft_z2z_in_place(
            &mut self.gpu.comps.c2.psi,
            &self.gpu.state.stream,
            &self.gpu.grid.fft_y,
            FftDirection::Inverse,
        )?;
        fft_z2z_in_place(
            &mut self.gpu.comps.c1.psi,
            &self.gpu.state.stream,
            &self.gpu.grid.fft_y,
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

        let op = if self.frame.is_none() {
            let mut op1_x = self
                .gpu
                .state
                .stream
                .alloc_zeros::<double2>(self.gpu.grid.x.mom.len())?;
            let mut op1_y = self
                .gpu
                .state
                .stream
                .alloc_zeros::<double2>(self.gpu.grid.y.mom.len())?;
            let mut op2_x = self
                .gpu
                .state
                .stream
                .alloc_zeros::<double2>(self.gpu.grid.x.mom.len())?;
            let mut op2_y = self
                .gpu
                .state
                .stream
                .alloc_zeros::<double2>(self.gpu.grid.y.mom.len())?;
            self.build_kinetic_operator_complex_gpu(
                (&mut op1_x, &mut op1_y),
                (&mut op2_x, &mut op2_y),
                dt,
            )?;
            Some((op1_x, op1_y, op2_x, op2_y))
        } else {
            None
        };

        let num_iter = num_iter
            .saturating_add(usize::from(op.is_none() && (num_iter & 1) != 0));

        if let Some(monitor) = self.evolve_monitor.as_mut() {
            monitor.start_run()?;
            self.monitor_evolve(0, num_iter, |condensate| {
                condensate.observables_gpu(condensate.real_time)
            })?;
        }

        for iter in 1..=num_iter {
            self.gpu.state.dirty_gpu();

            let midpoint = self.real_time + 0.5 * dt;
            let cycle_complete = (iter & 1) == 0;

            self.apply_position_step_complex_ssf2gpu(0.5 * dt, midpoint)?;

            if let Some((op1_x, op1_y, op2_x, op2_y)) = &op {
                self.apply_momentum_step_complex_ssf2gpu(
                    op1_x, op1_y, op2_x, op2_y,
                )?;
            } else if let Some(frame) = &self.frame {
                let omega = (frame.omega)(midpoint);
                self.apply_rotating_step_complex_ssf2gpu(
                    dt,
                    omega,
                    cycle_complete,
                )?;
            }

            self.apply_position_step_complex_ssf2gpu(0.5 * dt, midpoint)?;

            self.real_time += dt;

            self.monitor_evolve(iter, num_iter, |condensate| {
                condensate.observables_gpu(condensate.real_time)
            })?;
        }

        Ok(())
    }
}
