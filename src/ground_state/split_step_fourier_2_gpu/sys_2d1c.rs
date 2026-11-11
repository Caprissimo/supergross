use cudarc::cufft::FftDirection;
use cudarc::driver::{CudaSlice, PushKernelArg};

use crate::condensate::Condensate;
use crate::error::Result;
use crate::ground_state::{
    ConvergenceStatus, ResidualController, ResidualConvergence,
    residual_converged,
};
use crate::numerics::fft_z2z_in_place;
use crate::system::System2D1C;

impl Condensate<System2D1C> {
    fn build_and_apply_position_step_ssf2gpu(
        &mut self,
        step: f64,
        time: f64,
    ) -> Result<()> {
        let kernels =
            self.gpu.state.kernels.ground_state_ssf2.as_ref().unwrap();

        unsafe {
            self.gpu
                .state
                .stream
                .launch_builder(&kernels.build_and_apply_position_step)
                .arg(&mut self.gpu.comps.c1.psi)
                .arg(&mut self.gpu.comps.workspace)
                .arg(&self.gpu.grid.x.pos)
                .arg(&self.gpu.grid.y.pos)
                .arg(&step)
                .arg(&time)
                .arg(&self.grid.y.size_pow)
                .launch(self.gpu.state.launch_config)?;
        }

        Ok(())
    }

    fn apply_position_step_ssf2gpu(&mut self) -> Result<()> {
        unsafe {
            self.gpu
                .state
                .stream
                .launch_builder(&self.gpu.state.kernels.apply_position_step)
                .arg(&mut self.gpu.comps.c1.psi)
                .arg(&self.gpu.comps.workspace)
                .launch(self.gpu.state.launch_config)?;
        }

        Ok(())
    }

    fn apply_momentum_step_ssf2gpu(
        &mut self,
        operator_x: &CudaSlice<f64>,
        operator_y: &CudaSlice<f64>,
    ) -> Result<()> {
        let kernels =
            self.gpu.state.kernels.ground_state_ssf2.as_ref().unwrap();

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
                .arg(&self.grid.y.size_pow)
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

    fn apply_rotating_step_ssf2gpu(
        &mut self,
        step: f64,
        omega: f64,
        reverse: bool,
    ) -> Result<()> {
        if reverse {
            self.apply_rotating_step_y_ssf2gpu(step, omega)?;
            self.apply_rotating_step_x_ssf2gpu(step, omega)?;
        } else {
            self.apply_rotating_step_x_ssf2gpu(step, omega)?;
            self.apply_rotating_step_y_ssf2gpu(step, omega)?;
        }

        Ok(())
    }

    fn apply_rotating_step_x_ssf2gpu(
        &mut self,
        step: f64,
        omega: f64,
    ) -> Result<()> {
        let kernels = &self.frame.as_ref().unwrap().kernels;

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
                .arg(&step)
                .arg(&omega)
                .arg(&self.comps.c1.mass_inv)
                .arg(&self.grid.x.size_inv)
                .arg(&self.grid.y.size_pow)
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

    fn apply_rotating_step_y_ssf2gpu(
        &mut self,
        step: f64,
        omega: f64,
    ) -> Result<()> {
        let kernels = &self.frame.as_ref().unwrap().kernels;

        fft_z2z_in_place(
            &mut self.gpu.comps.c1.psi,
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
                .arg(&self.gpu.grid.x.pos)
                .arg(&self.gpu.grid.y.mom)
                .arg(&step)
                .arg(&omega)
                .arg(&self.comps.c1.mass_inv)
                .arg(&self.grid.y.size_inv)
                .arg(&self.grid.y.size_pow)
                .launch(self.gpu.state.launch_config)?;
        }

        fft_z2z_in_place(
            &mut self.gpu.comps.c1.psi,
            &self.gpu.state.stream,
            &self.gpu.grid.fft_y,
            FftDirection::Inverse,
        )?;

        Ok(())
    }

    pub(crate) fn ground_state_ssf2gpu(
        &mut self,
        mut dt: f64,
        max_iter: usize,
        convergence: Option<ResidualConvergence>,
    ) -> Result<ConvergenceStatus> {
        self.sync_gpu()?;
        self.gpu.state.dirty_gpu();

        self.normalize_gpu()?;

        let mut kinetic_operators = if self.frame.is_none() {
            let mut operator_x = self
                .gpu
                .state
                .stream
                .alloc_zeros::<f64>(self.gpu.grid.x.mom.len())?;
            let mut operator_y = self
                .gpu
                .state
                .stream
                .alloc_zeros::<f64>(self.gpu.grid.y.mom.len())?;
            self.build_kinetic_operator_gpu(
                (&mut operator_x, &mut operator_y),
                dt,
            )?;

            Some((operator_x, operator_y))
        } else {
            None
        };

        if let Some(monitor) = self.ground_state_monitor.as_mut() {
            monitor.start_run();
            self.monitor_ground_state(0, max_iter, dt, |condensate| {
                condensate.ensure_observables_kernels()?;
                condensate.observables_gpu(condensate.imaginary_time)
            })?;
        }

        let mut residual_controller = convergence.map(ResidualController::new);
        let mut status = if convergence.is_some() {
            ConvergenceStatus::NotConverged
        } else {
            ConvergenceStatus::NotChecked
        };

        self.ensure_ground_state_ssf2_kernels()?;

        for iter in 1..=max_iter {
            let midpoint = self.imaginary_time + 0.5 * dt;

            self.build_and_apply_position_step_ssf2gpu(0.5 * dt, midpoint)?;

            if let Some((operator_x, operator_y)) = &kinetic_operators {
                self.apply_momentum_step_ssf2gpu(operator_x, operator_y)?;
            } else {
                let omega = (self.frame.as_ref().unwrap().omega)(midpoint);
                self.apply_rotating_step_ssf2gpu(dt, omega, (iter & 1) == 0)?;
            }

            self.apply_position_step_ssf2gpu()?;

            self.normalize_gpu()?;

            self.imaginary_time += dt;

            self.monitor_ground_state(iter, max_iter, dt, |condensate| {
                condensate.ensure_observables_kernels()?;
                condensate.observables_gpu(condensate.imaginary_time)
            })?;

            if residual_converged!(
                residual_controller, dt, iter == max_iter,
                cycle_complete: self.frame.is_none() || (iter & 1) == 0,
                residual: self.residual_gpu(self.imaginary_time)?,
                rebuild: if let Some((operator_x, operator_y)) =
                    &mut kinetic_operators
                {
                    self.build_kinetic_operator_gpu(
                        (operator_x, operator_y),
                        dt,
                    )?;
                }
            ) {
                status = ConvergenceStatus::Converged;
                break;
            }
        }

        self.gpu.state.check_normalization_error_gpu()?;
        Ok(status)
    }
}
