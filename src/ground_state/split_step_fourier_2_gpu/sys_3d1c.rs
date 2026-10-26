use std::sync::Arc;

use cudarc::cufft::sys::double2;
use cudarc::cufft::{CudaFft, FftDirection};
use cudarc::driver::{
    CudaFunction, CudaSlice, CudaStream, LaunchConfig, PushKernelArg,
};
use cudarc::nvrtc::compile_ptx;

use crate::condensate::Condensate;
use crate::error::Result;
use crate::ground_state::{
    ConvergenceStatus, ResidualController, ResidualConvergence,
    ResidualDecision,
};
use crate::numerics::{
    component_norm_unweighted_gpu, fft_z2z_in_place, normalize_component_with,
};
use crate::operators::gpu::build_kinetic_operator_3d;
use crate::system::System3D1C;

fn apply_position_step(
    psi: &mut CudaSlice<double2>,
    x: &CudaSlice<f64>,
    y: &CudaSlice<f64>,
    z: &CudaSlice<f64>,
    step: f64,
    time: f64,
    unweighted_norm: &CudaSlice<f64>,
    target_unweighted_norm: f64,
    normalize: bool,
    ny_pow: u32,
    nz_pow: u32,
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
            .arg(unweighted_norm)
            .arg(&target_unweighted_norm)
            .arg(&normalize)
            .arg(&ny_pow)
            .arg(&nz_pow)
            .launch(config)?;
    }

    Ok(())
}

fn apply_momentum_step(
    psi: &mut CudaSlice<double2>,
    operator_x: &CudaSlice<f64>,
    operator_y: &CudaSlice<f64>,
    operator_z: &CudaSlice<f64>,
    ny_pow: u32,
    nz_pow: u32,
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
            .arg(&ny_pow)
            .arg(&nz_pow)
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

        let template = include_str!(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/kernels/ground_state/sys_3d1c.cu"
        ));
        let source = template
            .replace("__TRAP_POTENTIAL__", &self.gpu.comps.c1.v_ext)
            .replace("__INTERACTION_POTENTIAL__", &self.gpu.comps.c1.v_int);
        let ptx = compile_ptx(source)?;
        let module = self.gpu.state.context.load_module(ptx)?;
        let apply_position_step_kernel =
            module.load_function("apply_position_step")?;
        let apply_momentum_step_kernel =
            module.load_function("apply_momentum_step")?;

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
                &self.gpu.grid.x.pos,
                &self.gpu.grid.y.pos,
                &self.gpu.grid.z.pos,
                0.5 * dt,
                midpoint,
                &self.gpu.comps.c1.unweighted_norm,
                self.comps.c1.target_unweighted_norm,
                true,
                self.grid.y.n_pow,
                self.grid.z.n_pow,
                &self.gpu.state.stream,
                &apply_position_step_kernel,
                self.gpu.state.launch_config,
            )?;

            apply_momentum_step(
                &mut self.gpu.comps.c1.psi,
                &kinetic_operator_x,
                &kinetic_operator_y,
                &kinetic_operator_z,
                self.grid.y.n_pow,
                self.grid.z.n_pow,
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
                &self.gpu.comps.c1.unweighted_norm,
                self.comps.c1.target_unweighted_norm,
                false,
                self.grid.y.n_pow,
                self.grid.z.n_pow,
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

            let residual = self.gpu.residual_to_cpu(
                self.imaginary_time,
                self.comps.c1.mass_inv,
                self.grid.n_inv,
                self.comps.c1.target_unweighted_norm,
                self.grid.y.n_pow,
                self.grid.z.n_pow,
            )?;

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

        self.sync_cpu()?;

        Ok(status)
    }
}
