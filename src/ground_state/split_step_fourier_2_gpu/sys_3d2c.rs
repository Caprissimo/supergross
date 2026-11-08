use cudarc::cufft::FftDirection;
use cudarc::driver::{CudaSlice, PushKernelArg};

use crate::components::ComponentId;
use crate::condensate::Condensate;
use crate::error::Result;
use crate::ground_state::{
    ConvergenceStatus, ResidualController, ResidualConvergence,
    residual_converged,
};
use crate::numerics::fft_z2z_in_place;
use crate::system::System3D2C;

impl Condensate<System3D2C> {
    fn build_and_apply_position_step_ssf2gpu(
        &mut self,
        step: f64,
        time: f64,
    ) -> Result<()> {
        let psi1 = &mut self.gpu.comps.c1.psi;
        let psi2 = &mut self.gpu.comps.c2.psi;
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
            stream
                .launch_builder(kernel)
                .arg(psi1)
                .arg(psi2)
                .arg(workspace)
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
                .arg(&mut self.gpu.comps.c2.psi)
                .arg(&self.gpu.comps.workspace)
                .launch(state.launch_config)?;
        }

        Ok(())
    }

    fn apply_momentum_step_ssf2gpu(
        &mut self,
        operator1_x: &CudaSlice<f64>,
        operator1_y: &CudaSlice<f64>,
        operator1_z: &CudaSlice<f64>,
        operator2_x: &CudaSlice<f64>,
        operator2_y: &CudaSlice<f64>,
        operator2_z: &CudaSlice<f64>,
    ) -> Result<()> {
        let psi1 = &mut self.gpu.comps.c1.psi;
        let psi2 = &mut self.gpu.comps.c2.psi;
        let size_y_pow = self.grid.y.size_pow;
        let size_z_pow = self.grid.z.size_pow;
        let fft = &self.gpu.grid.fft;
        let state = &self.gpu.state;
        let stream = &state.stream;
        let kernels = state.kernels.ground_state_ssf2.as_ref().unwrap();
        let kernel = &kernels.apply_momentum_step;
        let config = state.launch_config;

        fft_z2z_in_place(psi1, stream, fft, FftDirection::Forward)?;
        fft_z2z_in_place(psi2, stream, fft, FftDirection::Forward)?;

        unsafe {
            stream
                .launch_builder(kernel)
                .arg(&mut *psi1)
                .arg(&mut *psi2)
                .arg(operator1_x)
                .arg(operator1_y)
                .arg(operator1_z)
                .arg(operator2_x)
                .arg(operator2_y)
                .arg(operator2_z)
                .arg(&size_y_pow)
                .arg(&size_z_pow)
                .launch(config)?;
        }

        fft_z2z_in_place(psi2, stream, fft, FftDirection::Inverse)?;
        fft_z2z_in_place(psi1, stream, fft, FftDirection::Inverse)?;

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

        let mut kinetic_operator_c1_x = self
            .gpu
            .state
            .stream
            .alloc_zeros::<f64>(self.gpu.grid.x.mom.len())?;
        let mut kinetic_operator_c1_y = self
            .gpu
            .state
            .stream
            .alloc_zeros::<f64>(self.gpu.grid.y.mom.len())?;
        let mut kinetic_operator_c1_z = self
            .gpu
            .state
            .stream
            .alloc_zeros::<f64>(self.gpu.grid.z.mom.len())?;
        let mut kinetic_operator_c2_x = self
            .gpu
            .state
            .stream
            .alloc_zeros::<f64>(self.gpu.grid.x.mom.len())?;
        let mut kinetic_operator_c2_y = self
            .gpu
            .state
            .stream
            .alloc_zeros::<f64>(self.gpu.grid.y.mom.len())?;
        let mut kinetic_operator_c2_z = self
            .gpu
            .state
            .stream
            .alloc_zeros::<f64>(self.gpu.grid.z.mom.len())?;
        self.build_kinetic_operator_gpu(
            (
                &mut kinetic_operator_c1_x,
                &mut kinetic_operator_c1_y,
                &mut kinetic_operator_c1_z,
            ),
            (
                &mut kinetic_operator_c2_x,
                &mut kinetic_operator_c2_y,
                &mut kinetic_operator_c2_z,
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

            self.build_and_apply_position_step_ssf2gpu(0.5 * dt, midpoint)?;

            self.apply_momentum_step_ssf2gpu(
                &kinetic_operator_c1_x,
                &kinetic_operator_c1_y,
                &kinetic_operator_c1_z,
                &kinetic_operator_c2_x,
                &kinetic_operator_c2_y,
                &kinetic_operator_c2_z,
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
                residual: {
                    let residual1 =
                        self.residual_gpu(ComponentId::First, self.imaginary_time)?;
                    let residual2 =
                        self.residual_gpu(ComponentId::Second, self.imaginary_time)?;
                    residual1.max(residual2)
                },
                rebuild: self.build_kinetic_operator_gpu(
                    (
                        &mut kinetic_operator_c1_x,
                        &mut kinetic_operator_c1_y,
                        &mut kinetic_operator_c1_z,
                    ),
                    (
                        &mut kinetic_operator_c2_x,
                        &mut kinetic_operator_c2_y,
                        &mut kinetic_operator_c2_z,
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
