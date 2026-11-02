use cudarc::cufft::FftDirection;
use cudarc::driver::{CudaSlice, PushKernelArg};

use crate::condensate::Condensate;
use crate::error::Result;
use crate::ground_state::{
    ConvergenceStatus, ResidualController, ResidualConvergence,
    residual_converged,
};
use crate::monitor::GroundStateInfo;
use crate::numerics::{fft_z2z_in_place, normalize_component_gpu};
use crate::system::System3D1C;

impl Condensate<System3D1C> {
    fn apply_position_step_ssf2gpu(
        &mut self,
        step: f64,
        time: f64,
    ) -> Result<()> {
        let psi = &mut self.gpu.comps.c1.psi;
        let x = &self.gpu.grid.x.pos;
        let y = &self.gpu.grid.y.pos;
        let z = &self.gpu.grid.z.pos;
        let size_y_pow = self.grid.y.size_pow;
        let size_z_pow = self.grid.z.size_pow;
        let state = &self.gpu.state;
        let stream = &state.stream;
        let kernels = state.kernels.split_step_fourier_2.as_ref().unwrap();
        let kernel = &kernels.apply_position_step;
        let config = state.launch_config;

        unsafe {
            stream
                .launch_builder(kernel)
                .arg(psi)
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
        let kernels = state.kernels.split_step_fourier_2.as_ref().unwrap();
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

        normalize_component_gpu(
            &mut self.gpu.comps.c1.psi,
            self.comps.c1.target_unweighted_norm,
            &mut self.gpu.state,
        )?;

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
        }

        let mut residual_controller = convergence.map(ResidualController::new);
        let mut status = if convergence.is_some() {
            ConvergenceStatus::NotConverged
        } else {
            ConvergenceStatus::NotChecked
        };

        self.gpu.ensure_split_step_fourier_2()?;

        for iter in 1..=max_iter {
            let midpoint = self.imaginary_time + 0.5 * dt;

            self.apply_position_step_ssf2gpu(0.5 * dt, midpoint)?;

            self.apply_momentum_step_ssf2gpu(
                &kinetic_operator_x,
                &kinetic_operator_y,
                &kinetic_operator_z,
            )?;

            self.apply_position_step_ssf2gpu(0.5 * dt, midpoint)?;

            normalize_component_gpu(
                &mut self.gpu.comps.c1.psi,
                self.comps.c1.target_unweighted_norm,
                &mut self.gpu.state,
            )?;

            self.imaginary_time += dt;

            if let Some(monitor) = self.ground_state_monitor.as_mut() {
                monitor.observe(
                    iter,
                    GroundStateInfo {
                        iteration: iter,
                        max_iterations: max_iter,
                        time: self.imaginary_time,
                        dt,
                    },
                );
            }

            if residual_converged!(
                residual_controller, dt, iter == max_iter,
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
