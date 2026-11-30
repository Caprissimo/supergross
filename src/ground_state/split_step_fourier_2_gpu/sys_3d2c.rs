use cudarc::cufft::FftDirection;
use cudarc::driver::{CudaSlice, PushKernelArg};

use crate::components::ComponentId;
use crate::condensate::Condensate;
use crate::error::Result;
use crate::ground_state::{
    AdaptiveResidualConvergence, ConvergenceStatus, ResidualController,
    residual_satisfied,
};
use crate::numerics::{
    fft_y_forward_into, fft_y_inverse_transposed_into, fft_z2z_in_place,
};
use crate::system::System3D2C;

impl Condensate<System3D2C> {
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
                .arg(&mut self.workspace.gpu1)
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
                .arg(&mut self.gpu.comps.c2.psi)
                .arg(&self.workspace.gpu1)
                .launch(self.gpu.state.launch_config)?;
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
                .arg(operator1_x)
                .arg(operator1_y)
                .arg(operator1_z)
                .arg(operator2_x)
                .arg(operator2_y)
                .arg(operator2_z)
                .arg(&self.grid.y.size_pow)
                .arg(&self.grid.z.size_pow)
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
                .arg(&self.gpu.grid.z.pos)
                .arg(&step)
                .arg(&omega_y)
                .arg(&omega_z)
                .arg(&self.comps.c1.mass_inv)
                .arg(&self.comps.c2.mass_inv)
                .arg(&self.grid.x.size_inv)
                .arg(&self.grid.y.size_pow)
                .arg(&self.grid.z.size_pow)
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

    fn apply_rotating_step_y_ssf2gpu(
        &mut self,
        step: f64,
        (omega_x, _, omega_z): (f64, f64, f64),
    ) -> Result<()> {
        let kernels = self.gpu.kernels.rotation.as_ref().unwrap();

        // Use the first component's storage as workspace for the second component
        // while the first is in workspace.gpu2:
        // c1 -> gpu2
        // c2 -> c1
        fft_y_forward_into(
            &self.gpu.comps.c1.psi,
            &mut self.workspace.gpu2,
            &self.gpu.state.stream,
            &self.gpu.grid,
            &self.gpu.kernels.transpose_yz,
        )?;
        fft_y_forward_into(
            &self.gpu.comps.c2.psi,
            &mut self.gpu.comps.c1.psi,
            &self.gpu.state.stream,
            &self.gpu.grid,
            &self.gpu.kernels.transpose_yz,
        )?;

        unsafe {
            self.gpu
                .state
                .stream
                .launch_builder(&kernels.apply_rotating_step_y)
                .arg(&mut self.workspace.gpu2)
                .arg(&mut self.gpu.comps.c1.psi)
                .arg(&self.gpu.grid.x.pos)
                .arg(&self.gpu.grid.y.mom)
                .arg(&self.gpu.grid.z.pos)
                .arg(&step)
                .arg(&omega_x)
                .arg(&omega_z)
                .arg(&self.comps.c1.mass_inv)
                .arg(&self.comps.c2.mass_inv)
                .arg(&self.grid.y.size_inv)
                .arg(&self.grid.y.size_pow)
                .arg(&self.grid.z.size_pow)
                .launch(self.gpu.state.launch_config)?;
        }

        fft_y_inverse_transposed_into(
            &mut self.gpu.comps.c1.psi,
            &mut self.gpu.comps.c2.psi,
            &self.gpu.state.stream,
            &self.gpu.grid,
            &self.gpu.kernels.transpose_yz,
        )?;
        fft_y_inverse_transposed_into(
            &mut self.workspace.gpu2,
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
        fft_z2z_in_place(
            &mut self.gpu.comps.c2.psi,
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
                .arg(&mut self.gpu.comps.c2.psi)
                .arg(&self.gpu.grid.x.pos)
                .arg(&self.gpu.grid.y.pos)
                .arg(&self.gpu.grid.z.mom)
                .arg(&step)
                .arg(&omega_x)
                .arg(&omega_y)
                .arg(&self.comps.c1.mass_inv)
                .arg(&self.comps.c2.mass_inv)
                .arg(&self.grid.z.size_inv)
                .arg(&self.grid.y.size_pow)
                .arg(&self.grid.z.size_pow)
                .launch(self.gpu.state.launch_config)?;
        }

        fft_z2z_in_place(
            &mut self.gpu.comps.c2.psi,
            &self.gpu.state.stream,
            &self.gpu.grid.fft_z,
            FftDirection::Inverse,
        )?;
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
                let mut operator1_x = self
                    .gpu
                    .state
                    .stream
                    .alloc_zeros::<f64>(self.gpu.grid.x.mom.len())?;
                let mut operator1_y = self
                    .gpu
                    .state
                    .stream
                    .alloc_zeros::<f64>(self.gpu.grid.y.mom.len())?;
                let mut operator1_z = self
                    .gpu
                    .state
                    .stream
                    .alloc_zeros::<f64>(self.gpu.grid.z.mom.len())?;
                let mut operator2_x = self
                    .gpu
                    .state
                    .stream
                    .alloc_zeros::<f64>(self.gpu.grid.x.mom.len())?;
                let mut operator2_y = self
                    .gpu
                    .state
                    .stream
                    .alloc_zeros::<f64>(self.gpu.grid.y.mom.len())?;
                let mut operator2_z = self
                    .gpu
                    .state
                    .stream
                    .alloc_zeros::<f64>(self.gpu.grid.z.mom.len())?;
                self.build_kinetic_operator_gpu(
                    (&mut operator1_x, &mut operator1_y, &mut operator1_z),
                    (&mut operator2_x, &mut operator2_y, &mut operator2_z),
                    dt,
                )?;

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

        let max_iter = max_iter.saturating_add(usize::from(
            kinetic_operators.is_none() && (max_iter & 1) != 0,
        ));

        let mut omega = (0.0, 0.0, 0.0);
        let mut angular_momentum = (0.0, 0.0, 0.0);
        if let Some(constraint) = self.ground_state_constraint.as_mut() {
            constraint.reset(self.imaginary_time);
            angular_momentum = self.mean_angular_momentum_axes_gpu()?;
        }

        let mut residual_controller = convergence.map(ResidualController::new);
        let convergence_enabled = convergence.is_some()
            || self.vector_constraint_convergence_enabled();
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

            self.build_and_apply_position_step_ssf2gpu(0.5 * dt, midpoint)?;

            if let Some((
                operator1_x,
                operator1_y,
                operator1_z,
                operator2_x,
                operator2_y,
                operator2_z,
            )) = &kinetic_operators
            {
                self.apply_momentum_step_ssf2gpu(
                    operator1_x,
                    operator1_y,
                    operator1_z,
                    operator2_x,
                    operator2_y,
                    operator2_z,
                )?;
            } else {
                if let Some(frame) = &self.frame {
                    omega = (frame.omega)(midpoint);
                } else if !cycle_complete {
                    omega = self.update_vector_multiplier(angular_momentum);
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
                angular_momentum = self.mean_angular_momentum_axes_gpu()?;
            }

            let angular_satisfied = self.vector_constraint_satisfied(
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
                    let residual1 =
                        self.residual_gpu(ComponentId::First, self.imaginary_time, omega)?;
                    let residual2 =
                        self.residual_gpu(ComponentId::Second, self.imaginary_time, omega)?;
                    residual1.max(residual2)
                },
                rebuild: if let Some((
                    operator1_x, operator1_y, operator1_z,
                    operator2_x, operator2_y, operator2_z,
                )) = &mut kinetic_operators {
                    self.build_kinetic_operator_gpu(
                        (operator1_x, operator1_y, operator1_z),
                        (operator2_x, operator2_y, operator2_z),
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
