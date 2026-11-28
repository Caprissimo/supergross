use cudarc::cufft::FftDirection;
use cudarc::driver::{CudaSlice, PushKernelArg};

use crate::condensate::Condensate;
use crate::error::Result;
use crate::ground_state::{
    AdaptiveResidualConvergence, ConvergenceStatus, ResidualController,
    residual_satisfied,
};
use crate::numerics::{
    fft_y_forward_into, fft_y_inverse_transposed_into, fft_z2z_in_place,
};
use crate::system::System3D1C;

impl Condensate<System3D1C> {
    fn build_and_apply_position_step_ssf2gpu(
        &mut self,
        step: f64,
        time: f64,
    ) -> Result<()> {
        let kernels = self.gpu.kernels.ground_state_ssf2.as_ref().unwrap();

        unsafe {
            let mut launch = self
                .gpu
                .state
                .stream
                .launch_builder(&kernels.build_and_apply_position_step);
            launch
                .arg(&mut self.gpu.comps.c1.psi)
                .arg(&mut self.gpu.comps.workspace);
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

    fn apply_position_step_ssf2gpu(&mut self) -> Result<()> {
        unsafe {
            self.gpu
                .state
                .stream
                .launch_builder(&self.gpu.kernels.operators.apply_real_operator)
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
        operator_z: &CudaSlice<f64>,
    ) -> Result<()> {
        let kernels = self.gpu.kernels.ground_state_ssf2.as_ref().unwrap();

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

    fn apply_rotating_step_ssf2gpu(
        &mut self,
        step: f64,
        omega: (f64, f64, f64),
        reverse: bool,
    ) -> Result<()> {
        if reverse {
            self.apply_rotating_step_z_ssf2gpu(step, omega)?;
            self.apply_rotating_step_y_ssf2gpu(step, omega)?;
            self.apply_rotating_step_x_ssf2gpu(step, omega)?;
        } else {
            self.apply_rotating_step_x_ssf2gpu(step, omega)?;
            self.apply_rotating_step_y_ssf2gpu(step, omega)?;
            self.apply_rotating_step_z_ssf2gpu(step, omega)?;
        }

        Ok(())
    }

    fn apply_rotating_step_x_ssf2gpu(
        &mut self,
        step: f64,
        (_, omega_y, omega_z): (f64, f64, f64),
    ) -> Result<()> {
        let kernels = self.gpu.kernels.rotation.as_ref().unwrap();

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

    fn apply_rotating_step_y_ssf2gpu(
        &mut self,
        step: f64,
        (omega_x, _, omega_z): (f64, f64, f64),
    ) -> Result<()> {
        let kernels = self.gpu.kernels.rotation.as_ref().unwrap();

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

    fn apply_rotating_step_z_ssf2gpu(
        &mut self,
        step: f64,
        (omega_x, omega_y, _): (f64, f64, f64),
    ) -> Result<()> {
        let kernels = self.gpu.kernels.rotation.as_ref().unwrap();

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

    pub(crate) fn ground_state_ssf2gpu(
        &mut self,
        mut dt: f64,
        max_iter: usize,
        convergence: Option<AdaptiveResidualConvergence>,
    ) -> Result<ConvergenceStatus> {
        self.sync_gpu()?;
        self.gpu.state.dirty_gpu();

        self.ensure_ground_state_ssf2_kernels()?;

        self.normalize_gpu()?;

        let mut kinetic_operators =
            if self.frame.is_none() && self.ground_state_constraint.is_none() {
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
                let mut operator_z = self
                    .gpu
                    .state
                    .stream
                    .alloc_zeros::<f64>(self.gpu.grid.z.mom.len())?;
                self.build_kinetic_operator_gpu(
                    (&mut operator_x, &mut operator_y, &mut operator_z),
                    dt,
                )?;
                Some((operator_x, operator_y, operator_z))
            } else {
                None
            };

        let max_iter = max_iter.saturating_add(usize::from(
            kinetic_operators.is_none() && (max_iter & 1) != 0,
        ));

        let mut omega = (0.0, 0.0, 0.0);
        let mut angular_momentum = (0.0, 0.0, 0.0);
        if let Some(constraint) = self.ground_state_constraint.as_mut() {
            constraint.reset(self.imaginary_time);
            angular_momentum = self.angular_momentum_axes_with_norm_gpu(
                self.comps.c1.normalization,
            )?;
        }

        let mut residual_controller = convergence.map(ResidualController::new);
        let convergence_enabled =
            convergence.is_some() || self.constraint_convergence_enabled();
        let mut status = if convergence_enabled {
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
            let cycle_complete = (iter & 1) == 0;

            self.update_dipolar_potential_gpu(midpoint)?;

            self.build_and_apply_position_step_ssf2gpu(0.5 * dt, midpoint)?;

            if let Some((operator_x, operator_y, operator_z)) =
                &kinetic_operators
            {
                self.apply_momentum_step_ssf2gpu(
                    operator_x, operator_y, operator_z,
                )?;
            } else {
                if let Some(frame) = &self.frame {
                    omega = (frame.omega)(midpoint);
                } else if !cycle_complete {
                    omega =
                        self.update_ground_state_multiplier(angular_momentum);
                }

                self.apply_rotating_step_ssf2gpu(dt, omega, cycle_complete)?;
            }

            self.apply_position_step_ssf2gpu()?;

            self.normalize_gpu()?;

            self.imaginary_time += dt;

            self.monitor_ground_state(iter, max_iter, dt, |condensate| {
                condensate.observables_gpu(condensate.imaginary_time)
            })?;

            if self.ground_state_constraint.is_some() && cycle_complete {
                angular_momentum = self.angular_momentum_axes_with_norm_gpu(
                    self.comps.c1.normalization,
                )?;
            }

            let angular_satisfied = self.ground_state_constraint_satisfied(
                cycle_complete.then_some(angular_momentum),
            );

            let residual_satisfied = residual_satisfied!(
                residual_controller, dt, iter == max_iter,
                cycle_complete: kinetic_operators.is_some() || cycle_complete,
                residual: {
                    let omega = self
                        .frame
                        .as_ref()
                        .map(|frame| (frame.omega)(self.imaginary_time))
                        .or_else(|| self.ground_state_effective_omega());
                    self.residual_gpu(self.imaginary_time, omega)?
                },
                rebuild: if let Some((operator_x, operator_y, operator_z)) =
                    &mut kinetic_operators
                {
                    self.build_kinetic_operator_gpu(
                        (operator_x, operator_y, operator_z),
                        dt,
                    )?;
                }
            );

            if convergence_enabled && residual_satisfied && angular_satisfied {
                status = ConvergenceStatus::Converged;
                break;
            }
        }

        self.gpu.state.check_normalization_error_gpu()?;
        Ok(status)
    }
}
