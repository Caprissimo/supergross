use std::sync::Arc;

use cudarc::cufft::FftDirection;
use cudarc::driver::{CudaContext, CudaFunction, PushKernelArg};
use cudarc::nvrtc::compile_ptx;

use crate::condensate::Condensate;
use crate::dipolar::CUTOFF_EXPANSION_THRESHOLD;
use crate::error::Result;
use crate::numerics::{fft_z2z_in_place, normalize_vector3};
use crate::system::System3D1C;

pub(crate) struct DipolarKernels3D1C {
    pub(crate) density_into_complex: CudaFunction,
    pub(crate) apply_dipolar_kernel: CudaFunction,
    pub(crate) dipolar_energy: CudaFunction,
}

impl DipolarKernels3D1C {
    pub(crate) fn compile(context: &Arc<CudaContext>) -> Result<Self> {
        let source = format!(
            "{}\n{}",
            include_str!(concat!(
                env!("CARGO_MANIFEST_DIR"),
                "/kernels/general.cu"
            )),
            include_str!(concat!(
                env!("CARGO_MANIFEST_DIR"),
                "/kernels/dipolar/sys_3d1c.cu"
            ))
            .replace(
                "__THRESHOLD_VALUE__",
                &format!("{CUTOFF_EXPANSION_THRESHOLD:.17e}"),
            ),
        );
        let ptx = compile_ptx(source)?;
        let module = context.load_module(ptx)?;

        Ok(Self {
            density_into_complex: module
                .load_function("density_into_complex")?,
            apply_dipolar_kernel: module
                .load_function("apply_dipolar_kernel")?,
            dipolar_energy: module.load_function("dipolar_energy")?,
        })
    }
}

impl Condensate<System3D1C> {
    pub(crate) fn update_dipolar_potential_gpu(
        &mut self,
        time: f64,
    ) -> Result<()> {
        let Some(dipolar) = &mut self.dipolar_interaction else {
            return Ok(());
        };

        let psi = &self.gpu.comps.c1.psi;
        let grid = &self.grid;
        let grid_gpu = &self.gpu.grid;
        let state = &self.gpu.state;
        let strength = (dipolar.strength)(time);
        let (ex, ey, ez) =
            normalize_vector3("direction", (dipolar.direction)(time))?;
        let radius = dipolar.cutoff_radius;
        let phi = &mut dipolar.workspace_gpu;
        let kernels = &dipolar.kernels;
        let stream = &state.stream;
        let fft = &grid_gpu.fft;
        let config = state.launch_config;

        unsafe {
            stream
                .launch_builder(&kernels.density_into_complex)
                .arg(&mut *phi)
                .arg(psi)
                .launch(config)?;
        }

        fft_z2z_in_place(phi, stream, fft, FftDirection::Forward)?;

        unsafe {
            stream
                .launch_builder(&kernels.apply_dipolar_kernel)
                .arg(&mut *phi)
                .arg(&grid_gpu.x.mom)
                .arg(&grid_gpu.y.mom)
                .arg(&grid_gpu.z.mom)
                .arg(&strength)
                .arg(&ex)
                .arg(&ey)
                .arg(&ez)
                .arg(&radius)
                .arg(&grid.grid_size_inv)
                .arg(&grid.y.size_pow)
                .arg(&grid.z.size_pow)
                .launch(config)?;
        }

        fft_z2z_in_place(phi, stream, fft, FftDirection::Inverse)?;

        Ok(())
    }
}
