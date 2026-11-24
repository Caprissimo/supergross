use cudarc::cufft::FftDirection;
use cudarc::driver::{CudaSlice, PushKernelArg};

use crate::components::ComponentId;
use crate::condensate::Condensate;
use crate::error::Result;
use crate::ground_state::{
    ConvergenceStatus, ResidualController, ResidualConvergence,
    residual_satisfied,
};
use crate::numerics::fft_z2z_in_place;
use crate::system::System1D2C;

impl Condensate<System1D2C> {
    fn build_and_apply_position_step_ssf2gpu(
        &mut self,
        step: f64,
        time: f64,
    ) -> Result<()> {
        let kernels = self.gpu.kernels.ground_state_ssf2.as_ref().unwrap();

        unsafe {
            self.gpu
                .state
                .stream
                .launch_builder(&kernels.build_and_apply_position_step)
                .arg(&mut self.gpu.comps.c1.psi)
                .arg(&mut self.gpu.comps.c2.psi)
                .arg(&mut self.gpu.comps.workspace)
                .arg(&self.gpu.grid.x.pos)
                .arg(&step)
                .arg(&time)
                .launch(self.gpu.state.launch_config)?;
        }

        Ok(())
    }

    fn apply_position_step_ssf2gpu(&mut self) -> Result<()> {
        unsafe {
            self.gpu
                .state
                .stream
                .launch_builder(&self.gpu.kernels.operators.apply_real_operator)
                .arg(&mut self.gpu.comps.c1.psi)
                .arg(&mut self.gpu.comps.c2.psi)
                .arg(&self.gpu.comps.workspace)
                .launch(self.gpu.state.launch_config)?;
        }

        Ok(())
    }

    fn apply_momentum_step_ssf2gpu(
        &mut self,
        operator1: &CudaSlice<f64>,
        operator2: &CudaSlice<f64>,
    ) -> Result<()> {
        let kernels = self.gpu.kernels.ground_state_ssf2.as_ref().unwrap();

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
                .arg(operator1)
                .arg(operator2)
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

    pub(crate) fn ground_state_ssf2gpu(
        &mut self,
        mut dt: f64,
        max_iter: usize,
        convergence: Option<ResidualConvergence>,
    ) -> Result<ConvergenceStatus> {
        self.sync_gpu()?;
        self.gpu.state.dirty_gpu();

        self.ensure_ground_state_ssf2_kernels()?;

        self.normalize_gpu()?;

        let mut kinetic_operator_c1 = self
            .gpu
            .state
            .stream
            .alloc_zeros::<f64>(self.gpu.grid.x.mom.len())?;
        let mut kinetic_operator_c2 = self
            .gpu
            .state
            .stream
            .alloc_zeros::<f64>(self.gpu.grid.x.mom.len())?;
        let mut operator_velocity = None;

        let mut residual_controller = convergence.map(ResidualController::new);
        let mut status = if convergence.is_some() {
            ConvergenceStatus::NotConverged
        } else {
            ConvergenceStatus::NotChecked
        };

        if let Some(monitor) = self.ground_state_monitor.as_mut() {
            monitor.start_run();
            self.monitor_ground_state(0, max_iter, dt, |condensate| {
                condensate.observables_gpu(condensate.imaginary_time)
            })?;
        }

        for iter in 1..=max_iter {
            let midpoint = self.imaginary_time + 0.5 * dt;
            let velocity = self
                .frame
                .as_ref()
                .map_or(0.0, |frame| (frame.velocity)(midpoint));
            if operator_velocity != Some(velocity) {
                self.build_kinetic_operator_gpu(
                    &mut kinetic_operator_c1,
                    &mut kinetic_operator_c2,
                    dt,
                    velocity,
                )?;
                operator_velocity = Some(velocity);
            }

            self.build_and_apply_position_step_ssf2gpu(0.5 * dt, midpoint)?;

            self.apply_momentum_step_ssf2gpu(
                &kinetic_operator_c1,
                &kinetic_operator_c2,
            )?;

            self.apply_position_step_ssf2gpu()?;

            self.normalize_gpu()?;

            self.imaginary_time += dt;

            self.monitor_ground_state(iter, max_iter, dt, |condensate| {
                condensate.observables_gpu(condensate.imaginary_time)
            })?;

            let residual_satisfied = residual_satisfied!(
                residual_controller, dt, iter == max_iter,
                cycle_complete: true,
                residual: {
                    let velocity = self.frame.as_ref().map_or(0.0, |frame| {
                        (frame.velocity)(self.imaginary_time)
                    });
                    let residual1 =
                        self.residual_gpu(ComponentId::First, self.imaginary_time, velocity)?;
                    let residual2 =
                        self.residual_gpu(ComponentId::Second, self.imaginary_time, velocity)?;
                    residual1.max(residual2)
                },
                rebuild: operator_velocity = None
            );

            if convergence.is_some() && residual_satisfied {
                status = ConvergenceStatus::Converged;
                break;
            }
        }

        self.gpu.state.check_normalization_error_gpu()?;
        Ok(status)
    }
}
