use std::sync::Arc;

use cudarc::cufft::sys::double2;
use cudarc::cufft::{CudaFft, FftDirection};
use cudarc::driver::{
    CudaFunction, CudaSlice, CudaStream, LaunchConfig, PushKernelArg,
};

use crate::condensate::Condensate;
use crate::error::Result;
use crate::ground_state::{
    ConvergenceStatus, ResidualController, ResidualConvergence,
    ResidualDecision,
};
use crate::numerics::{fft_z2z_in_place, normalize_component_gpu};
use crate::operators::gpu::build_kinetic_operator_3d;
use crate::system::System3D1C;

fn apply_position_step(
    psi: &mut CudaSlice<double2>,
    x: &CudaSlice<f64>,
    y: &CudaSlice<f64>,
    z: &CudaSlice<f64>,
    step: f64,
    time: f64,
    size_y_pow: u32,
    size_z_pow: u32,
    stream: &Arc<CudaStream>,
    kernel: &CudaFunction,
    config: LaunchConfig,
) -> Result<()> {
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

fn apply_momentum_step(
    psi: &mut CudaSlice<double2>,
    operator_x: &CudaSlice<f64>,
    operator_y: &CudaSlice<f64>,
    operator_z: &CudaSlice<f64>,
    size_y_pow: u32,
    size_z_pow: u32,
    stream: &Arc<CudaStream>,
    kernel: &CudaFunction,
    config: LaunchConfig,
    fft: &CudaFft,
) -> Result<()> {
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

impl Condensate<System3D1C> {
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
        build_kinetic_operator_3d(
            (
                &self.gpu.grid.x.mom,
                &self.gpu.grid.y.mom,
                &self.gpu.grid.z.mom,
            ),
            (
                &mut kinetic_operator_x,
                &mut kinetic_operator_y,
                &mut kinetic_operator_z,
            ),
            dt,
            self.comps.c1.mass_inv,
            self.grid.grid_size_inv,
            &self.gpu.state.stream,
            &self.gpu.state.kernels.general.build_kinetic_operator,
        )?;

        let mut residual_controller = convergence.map(ResidualController::new);
        let mut status = if convergence.is_some() {
            ConvergenceStatus::NotConverged
        } else {
            ConvergenceStatus::NotChecked
        };

        self.gpu.ensure_split_step_fourier_2()?;
        let kernels = self
            .gpu
            .state
            .kernels
            .split_step_fourier_2
            .as_ref()
            .unwrap();
        let apply_position_step_kernel = kernels.apply_position_step.clone();
        let apply_momentum_step_kernel = kernels.apply_momentum_step.clone();

        for iter in 1..=max_iter {
            let midpoint = self.imaginary_time + 0.5 * dt;

            apply_position_step(
                &mut self.gpu.comps.c1.psi,
                &self.gpu.grid.x.pos,
                &self.gpu.grid.y.pos,
                &self.gpu.grid.z.pos,
                0.5 * dt,
                midpoint,
                self.grid.y.size_pow,
                self.grid.z.size_pow,
                &self.gpu.state.stream,
                &apply_position_step_kernel,
                self.gpu.state.launch_config,
            )?;

            apply_momentum_step(
                &mut self.gpu.comps.c1.psi,
                &kinetic_operator_x,
                &kinetic_operator_y,
                &kinetic_operator_z,
                self.grid.y.size_pow,
                self.grid.z.size_pow,
                &self.gpu.state.stream,
                &apply_momentum_step_kernel,
                self.gpu.state.launch_config,
                &self.gpu.grid.fft,
            )?;

            apply_position_step(
                &mut self.gpu.comps.c1.psi,
                &self.gpu.grid.x.pos,
                &self.gpu.grid.y.pos,
                &self.gpu.grid.z.pos,
                0.5 * dt,
                midpoint,
                self.grid.y.size_pow,
                self.grid.z.size_pow,
                &self.gpu.state.stream,
                &apply_position_step_kernel,
                self.gpu.state.launch_config,
            )?;

            normalize_component_gpu(
                &mut self.gpu.comps.c1.psi,
                self.comps.c1.target_unweighted_norm,
                &mut self.gpu.state,
            )?;

            self.imaginary_time += dt;

            // TODO: Add proper progress printing
            if iter % 1000 == 0 {
                println!("iteration {iter}/{max_iter}");
            }

            let Some(controller) = residual_controller.as_mut() else {
                continue;
            };

            if !controller.should_check(dt) && iter != max_iter {
                continue;
            }

            let residual = self.residual_gpu(self.imaginary_time)?;

            match controller.observe(residual) {
                ResidualDecision::Continue => {}
                ResidualDecision::Converged => {
                    status = ConvergenceStatus::Converged;
                    break;
                }
                ResidualDecision::ReduceStep { factor } => {
                    dt *= factor;
                    build_kinetic_operator_3d(
                        (
                            &self.gpu.grid.x.mom,
                            &self.gpu.grid.y.mom,
                            &self.gpu.grid.z.mom,
                        ),
                        (
                            &mut kinetic_operator_x,
                            &mut kinetic_operator_y,
                            &mut kinetic_operator_z,
                        ),
                        dt,
                        self.comps.c1.mass_inv,
                        self.grid.grid_size_inv,
                        &self.gpu.state.stream,
                        &self.gpu.state.kernels.general.build_kinetic_operator,
                    )?;
                }
            }
        }

        self.gpu.state.check_normalization_error_gpu()?;
        Ok(status)
    }
}
