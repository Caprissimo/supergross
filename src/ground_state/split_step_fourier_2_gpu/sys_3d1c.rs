use cudarc::cufft::FftDirection;
use cudarc::driver::{CudaSlice, PushKernelArg};

use crate::condensate::Condensate;
use crate::error::Result;
use crate::ground_state::{
    ConvergenceStatus, ResidualController, ResidualConvergence,
    residual_converged,
};
use crate::numerics::fft_z2z_in_place;
use crate::system::System3D1C;

impl Condensate<System3D1C> {
    fn build_and_apply_position_step_ssf2gpu(
        &mut self,
        step: f64,
        time: f64,
    ) -> Result<()> {
        let psi = &mut self.gpu.comps.c1.psi;
        let workspace = &mut self.gpu.comps.workspace;
        let x = &self.gpu.grid.x.pos;
        let y = &self.gpu.grid.y.pos;
        let z = &self.gpu.grid.z.pos;
        let size_y_pow = self.grid.y.size_pow;
        let size_z_pow = self.grid.z.size_pow;
        let state = &self.gpu.state;
        let stream = &state.stream;
        let kernels = state.kernels.ground_state_ssf2.as_ref().unwrap();
        let kernel = &kernels.build_and_apply_position_step;
        let config = state.launch_config;

        unsafe {
            let mut launch = stream.launch_builder(kernel);
            launch.arg(psi).arg(workspace);
            if let Some(dipolar) = &self.dipolar_interaction {
                launch.arg(&dipolar.workspace_gpu);
            }
            launch
                .arg(x)
                .arg(y)
                .arg(z)
                .arg(&step)
                .arg(&time)
                .arg(&size_y_pow)
                .arg(&size_z_pow)
                .launch(config)?;
        }

        Ok(())
    }

    fn apply_position_step_ssf2gpu(&mut self) -> Result<()> {
        let state = &self.gpu.state;

        unsafe {
            state
                .stream
                .launch_builder(&state.kernels.apply_position_step)
                .arg(&mut self.gpu.comps.c1.psi)
                .arg(&self.gpu.comps.workspace)
                .launch(state.launch_config)?;
        }

        Ok(())
    }

    fn apply_momentum_step_ssf2gpu(
        &mut self,
        operator_x: &CudaSlice<f64>,
        operator_y: &CudaSlice<f64>,
        operator_z: &CudaSlice<f64>,
    ) -> Result<()> {
        let psi = &mut self.gpu.comps.c1.psi;
        let size_y_pow = self.grid.y.size_pow;
        let size_z_pow = self.grid.z.size_pow;
        let fft = &self.gpu.grid.fft;
        let state = &self.gpu.state;
        let stream = &state.stream;
        let kernels = state.kernels.ground_state_ssf2.as_ref().unwrap();
        let kernel = &kernels.apply_momentum_step;
        let config = state.launch_config;

        fft_z2z_in_place(psi, stream, fft, FftDirection::Forward)?;

        unsafe {
            stream
                .launch_builder(kernel)
                .arg(&mut *psi)
                .arg(operator_x)
                .arg(operator_y)
                .arg(operator_z)
                .arg(&size_y_pow)
                .arg(&size_z_pow)
                .launch(config)?;
        }

        fft_z2z_in_place(psi, stream, fft, FftDirection::Inverse)?;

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

        let mut kinetic_operator_x = self
            .gpu
            .state
            .stream
            .alloc_zeros::<f64>(self.gpu.grid.x.mom.len())?;
        let mut kinetic_operator_y = self
            .gpu
            .state
            .stream
            .alloc_zeros::<f64>(self.gpu.grid.y.mom.len())?;
        let mut kinetic_operator_z = self
            .gpu
            .state
            .stream
            .alloc_zeros::<f64>(self.gpu.grid.z.mom.len())?;
        self.build_kinetic_operator_gpu(
            (
                &mut kinetic_operator_x,
                &mut kinetic_operator_y,
                &mut kinetic_operator_z,
            ),
            dt,
        )?;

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

            self.update_dipolar_potential_gpu(midpoint)?;

            self.build_and_apply_position_step_ssf2gpu(0.5 * dt, midpoint)?;

            self.apply_momentum_step_ssf2gpu(
                &kinetic_operator_x,
                &kinetic_operator_y,
                &kinetic_operator_z,
            )?;

            self.apply_position_step_ssf2gpu()?;

            self.normalize_gpu()?;

            self.imaginary_time += dt;

            self.monitor_ground_state(iter, max_iter, dt, |condensate| {
                condensate.ensure_observables_kernels()?;
                condensate.observables_gpu(condensate.imaginary_time)
            })?;

            if residual_converged!(
                residual_controller, dt, iter == max_iter,
                cycle_complete: true,
                residual: self.residual_gpu(self.imaginary_time)?,
                rebuild: self.build_kinetic_operator_gpu(
                    (
                        &mut kinetic_operator_x,
                        &mut kinetic_operator_y,
                        &mut kinetic_operator_z,
                    ),
                    dt,
                )?
            ) {
                status = ConvergenceStatus::Converged;
                break;
            }
        }

        self.gpu.state.check_normalization_error_gpu()?;
        Ok(status)
    }
}
