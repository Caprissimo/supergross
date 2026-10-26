use std::sync::Arc;

use cudarc::cufft::sys::double2;
use cudarc::cufft::{CudaFft, FftDirection};
use cudarc::driver::{
    CudaFunction, CudaSlice, CudaStream, LaunchConfig, PushKernelArg,
};
use cudarc::nvrtc::compile_ptx;

use crate::components::ComponentId;
use crate::condensate::Condensate;
use crate::error::Result;
use crate::ground_state::{
    ConvergenceStatus, ResidualController, ResidualConvergence,
    ResidualDecision,
};
use crate::numerics::{
    component_norm_unweighted_gpu, fft_z2z_in_place, normalize_component_with,
};
use crate::operators::gpu::build_kinetic_operator_1d;
use crate::system::System1D2C;

fn apply_position_step(
    psi1: &mut CudaSlice<double2>,
    psi2: &mut CudaSlice<double2>,
    x: &CudaSlice<f64>,
    step: f64,
    time: f64,
    unweighted_norm1: &CudaSlice<f64>,
    unweighted_norm2: &CudaSlice<f64>,
    target_unweighted_norm1: f64,
    target_unweighted_norm2: f64,
    normalize: bool,
    stream: &Arc<CudaStream>,
    kernel: &CudaFunction,
    config: LaunchConfig,
) -> Result<()> {
    unsafe {
        stream
            .launch_builder(kernel)
            .arg(psi1)
            .arg(psi2)
            .arg(x)
            .arg(&step)
            .arg(&time)
            .arg(unweighted_norm1)
            .arg(unweighted_norm2)
            .arg(&target_unweighted_norm1)
            .arg(&target_unweighted_norm2)
            .arg(&normalize)
            .launch(config)?;
    }

    Ok(())
}

fn apply_momentum_step(
    psi1: &mut CudaSlice<double2>,
    psi2: &mut CudaSlice<double2>,
    operator1: &CudaSlice<f64>,
    operator2: &CudaSlice<f64>,
    stream: &Arc<CudaStream>,
    kernel: &CudaFunction,
    config: LaunchConfig,
    fft: &CudaFft,
) -> Result<()> {
    fft_z2z_in_place(psi1, stream, fft, FftDirection::Forward)?;
    fft_z2z_in_place(psi2, stream, fft, FftDirection::Forward)?;

    unsafe {
        stream
            .launch_builder(kernel)
            .arg(&mut *psi1)
            .arg(&mut *psi2)
            .arg(operator1)
            .arg(operator2)
            .launch(config)?;
    }

    fft_z2z_in_place(psi1, stream, fft, FftDirection::Inverse)?;
    fft_z2z_in_place(psi2, stream, fft, FftDirection::Inverse)?;

    Ok(())
}

impl Condensate<System1D2C> {
    pub(crate) fn ground_state_ssf2gpu(
        &mut self,
        mut dt: f64,
        max_iter: usize,
        convergence: Option<ResidualConvergence>,
    ) -> Result<ConvergenceStatus> {
        self.sync_gpu()?;
        self.gpu.state.dirty_gpu();

        let template = include_str!(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/kernels/ground_state/sys_1d2c.cu"
        ));
        let source = template
            .replace("__TRAP_POTENTIAL_1__", &self.gpu.comps.c1.v_ext)
            .replace("__INTERACTION_POTENTIAL_1__", &self.gpu.comps.c1.v_int)
            .replace("__TRAP_POTENTIAL_2__", &self.gpu.comps.c2.v_ext)
            .replace("__INTERACTION_POTENTIAL_2__", &self.gpu.comps.c2.v_int);
        let ptx = compile_ptx(source)?;
        let module = self.gpu.state.context.load_module(ptx)?;
        let apply_position_step_kernel =
            module.load_function("apply_position_step")?;
        let apply_momentum_step_kernel =
            module.load_function("apply_momentum_step")?;

        let mut kinetic_operator_c1 = self
            .gpu
            .state
            .stream
            .alloc_zeros::<f64>(self.gpu.grid.x.mom.len())?;
        build_kinetic_operator_1d(
            &self.gpu.grid.x.mom,
            &mut kinetic_operator_c1,
            dt,
            self.comps.c1.mass_inv,
            self.grid.n_inv,
            &self.gpu.state.stream,
            &self.gpu.state.kernels.build_kinetic_operator,
        )?;
        let mut kinetic_operator_c2 = self
            .gpu
            .state
            .stream
            .alloc_zeros::<f64>(self.gpu.grid.x.mom.len())?;
        build_kinetic_operator_1d(
            &self.gpu.grid.x.mom,
            &mut kinetic_operator_c2,
            dt,
            self.comps.c2.mass_inv,
            self.grid.n_inv,
            &self.gpu.state.stream,
            &self.gpu.state.kernels.build_kinetic_operator,
        )?;

        component_norm_unweighted_gpu(
            &self.gpu.comps.c1.psi,
            &mut self.gpu.comps.c1.unweighted_norm,
            self.grid.n as i32,
            &self.gpu.state.stream,
            &self.gpu.state.blas,
        )?;
        component_norm_unweighted_gpu(
            &self.gpu.comps.c2.psi,
            &mut self.gpu.comps.c2.unweighted_norm,
            self.grid.n as i32,
            &self.gpu.state.stream,
            &self.gpu.state.blas,
        )?;

        let mut residual_controller = convergence.map(ResidualController::new);
        let mut status = if convergence.is_some() {
            ConvergenceStatus::NotConverged
        } else {
            ConvergenceStatus::NotChecked
        };

        for iter in 1..=max_iter {
            let midpoint = self.imaginary_time + 0.5 * dt;

            apply_position_step(
                &mut self.gpu.comps.c1.psi,
                &mut self.gpu.comps.c2.psi,
                &self.gpu.grid.x.pos,
                0.5 * dt,
                midpoint,
                &self.gpu.comps.c1.unweighted_norm,
                &self.gpu.comps.c2.unweighted_norm,
                self.comps.c1.target_unweighted_norm,
                self.comps.c2.target_unweighted_norm,
                true,
                &self.gpu.state.stream,
                &apply_position_step_kernel,
                self.gpu.state.launch_config,
            )?;

            apply_momentum_step(
                &mut self.gpu.comps.c1.psi,
                &mut self.gpu.comps.c2.psi,
                &kinetic_operator_c1,
                &kinetic_operator_c2,
                &self.gpu.state.stream,
                &apply_momentum_step_kernel,
                self.gpu.state.launch_config,
                &self.gpu.grid.fft,
            )?;

            apply_position_step(
                &mut self.gpu.comps.c1.psi,
                &mut self.gpu.comps.c2.psi,
                &self.gpu.grid.x.pos,
                0.5 * dt,
                midpoint,
                &self.gpu.comps.c1.unweighted_norm,
                &self.gpu.comps.c2.unweighted_norm,
                self.comps.c1.target_unweighted_norm,
                self.comps.c2.target_unweighted_norm,
                false,
                &self.gpu.state.stream,
                &apply_position_step_kernel,
                self.gpu.state.launch_config,
            )?;

            component_norm_unweighted_gpu(
                &self.gpu.comps.c1.psi,
                &mut self.gpu.comps.c1.unweighted_norm,
                self.grid.n as i32,
                &self.gpu.state.stream,
                &self.gpu.state.blas,
            )?;
            component_norm_unweighted_gpu(
                &self.gpu.comps.c2.psi,
                &mut self.gpu.comps.c2.unweighted_norm,
                self.grid.n as i32,
                &self.gpu.state.stream,
                &self.gpu.state.blas,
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

            let target_unweighted_norm = (
                self.comps.c1.target_unweighted_norm,
                self.comps.c2.target_unweighted_norm,
            );
            let residual1 = self.gpu.residual_to_cpu(
                ComponentId::First,
                self.imaginary_time,
                self.comps.c1.mass_inv,
                self.grid.n_inv,
                target_unweighted_norm,
            )?;
            let residual2 = self.gpu.residual_to_cpu(
                ComponentId::Second,
                self.imaginary_time,
                self.comps.c2.mass_inv,
                self.grid.n_inv,
                target_unweighted_norm,
            )?;
            let residual = residual1.max(residual2);

            match controller.observe(residual) {
                ResidualDecision::Continue => {}
                ResidualDecision::Converged => {
                    status = ConvergenceStatus::Converged;
                    break;
                }
                ResidualDecision::ReduceStep { factor } => {
                    dt *= factor;
                    build_kinetic_operator_1d(
                        &self.gpu.grid.x.mom,
                        &mut kinetic_operator_c1,
                        dt,
                        self.comps.c1.mass_inv,
                        self.grid.n_inv,
                        &self.gpu.state.stream,
                        &self.gpu.state.kernels.build_kinetic_operator,
                    )?;
                    build_kinetic_operator_1d(
                        &self.gpu.grid.x.mom,
                        &mut kinetic_operator_c2,
                        dt,
                        self.comps.c2.mass_inv,
                        self.grid.n_inv,
                        &self.gpu.state.stream,
                        &self.gpu.state.kernels.build_kinetic_operator,
                    )?;
                }
            }
        }

        // Needed since normalization is done at the first space step
        normalize_component_with(
            &mut self.gpu.comps.c1.psi,
            &self.gpu.comps.c1.unweighted_norm,
            self.comps.c1.target_unweighted_norm,
            &self.gpu.state.stream,
            &self.gpu.state.kernels.normalize_component_with,
            self.gpu.state.launch_config,
        )?;
        normalize_component_with(
            &mut self.gpu.comps.c2.psi,
            &self.gpu.comps.c2.unweighted_norm,
            self.comps.c2.target_unweighted_norm,
            &self.gpu.state.stream,
            &self.gpu.state.kernels.normalize_component_with,
            self.gpu.state.launch_config,
        )?;

        self.sync_cpu()?;

        Ok(status)
    }
}
