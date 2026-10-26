use std::sync::Arc;

use cudarc::driver::{CudaContext, CudaFunction};
use cudarc::nvrtc::compile_ptx;
use ndarray::Ix3;

use super::{GpuState, SyncState};
use crate::closure::Closure;
use crate::components::{
    OneComponent, OneComponentGpu, copy_psi_dtoh, copy_psi_htod,
};
use crate::condensate::Condensate;
use crate::error::Result;
use crate::grid::{Grid3D, Grid3DGpu};
use crate::system::{Interaction1C, System3D1C, Trap3D};

pub struct GpuSystem3D1C {
    pub(crate) grid: Grid3DGpu,
    pub(crate) comps: OneComponentGpu,
    pub(crate) kernels: Kernels3D1C,
    pub(crate) state: GpuState,
}

pub(crate) struct Kernels3D1C {
    pub(crate) apply_kinetic_operator: CudaFunction,
    pub(crate) gpe_potential: Option<CudaFunction>,
}

impl Kernels3D1C {
    pub(crate) fn new(context: &Arc<CudaContext>) -> Result<Self> {
        let module = include_str!(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/kernels/operators/three_dimensions.cu"
        ));
        let ptx = compile_ptx(module)?;
        let module = context.load_module(ptx)?;

        Ok(Self {
            apply_kinetic_operator: module
                .load_function("apply_kinetic_operator")?,
            gpe_potential: None,
        })
    }
}

impl GpuSystem3D1C {
    pub(crate) fn new(
        grid: &Grid3D,
        comps: &OneComponent<Ix3, Trap3D, Interaction1C>,
    ) -> Result<Self> {
        let n = grid.n as u32;
        let state = GpuState::new(n)?;
        let v_ext = "__device__ double v_ext(double x, double y, double z, double t) { return 0.0; }".into();
        let v_int =
            "__device__ double v_int(double n, double t) { return 0.0; }"
                .into();
        Ok(Self {
            grid: Grid3DGpu::new(grid, &state.stream)?,
            comps: OneComponentGpu::new(comps, v_ext, v_int, &state.stream)?,
            kernels: Kernels3D1C::new(&state.context)?,
            state,
        })
    }

    pub(crate) fn ensure_gpe_potential(&mut self) -> Result<()> {
        if self.kernels.gpe_potential.is_none() {
            let source = include_str!(concat!(
                env!("CARGO_MANIFEST_DIR"),
                "/kernels/operators/sys_3d1c.cu"
            ))
            .replace("__TRAP_POTENTIAL__", &self.comps.c1.v_ext)
            .replace("__INTERACTION_POTENTIAL__", &self.comps.c1.v_int);
            let ptx = compile_ptx(source)?;
            let module = self.state.context.load_module(ptx)?;
            self.kernels.gpe_potential =
                Some(module.load_function("add_gpe_potential")?);
        }

        Ok(())
    }
}

impl Condensate<System3D1C> {
    pub(crate) fn sync_cpu(&mut self) -> Result<()> {
        if self.gpu.state.sync == SyncState::GpuNewer {
            self.psi_dtoh()?;
            self.gpu.state.sync = SyncState::Synced;
        }

        Ok(())
    }

    pub(crate) fn sync_gpu(&mut self) -> Result<()> {
        if self.gpu.state.sync == SyncState::CpuNewer {
            self.psi_htod()?;
            self.gpu.state.sync = SyncState::Synced;
        }

        Ok(())
    }

    pub(crate) fn psi_htod(&mut self) -> Result<()> {
        copy_psi_htod(
            &self.comps.c1.psi,
            &mut self.gpu.comps.c1.psi,
            &self.gpu.state.stream,
        )
    }

    pub(crate) fn psi_dtoh(&mut self) -> Result<()> {
        copy_psi_dtoh(
            &self.gpu.comps.c1.psi,
            &mut self.comps.c1.psi,
            &self.gpu.state.stream,
        )
    }

    pub fn set_trap<F>(&mut self, trap: Closure<F>)
    where
        F: Fn((f64, f64, f64), f64) -> f64 + Send + Sync + 'static,
    {
        let (cpu, arguments, body) = trap.into_parts();
        self.comps.c1.v_ext = Arc::new(cpu);
        self.gpu.comps.c1.v_ext = format!(
            "__device__ double v_ext(double {}, double {}, double {}, double {}) {{ {} }}",
            arguments[0], arguments[1], arguments[2], arguments[3], body,
        );
        self.gpu.kernels.gpe_potential = None;
    }

    pub fn set_interaction_potential<F>(
        &mut self,
        interaction_potential: Closure<F>,
    ) where
        F: Fn(f64, f64) -> f64 + Send + Sync + 'static,
    {
        let (cpu, arguments, body) = interaction_potential.into_parts();
        self.comps.c1.v_int = Arc::new(cpu);
        self.gpu.comps.c1.v_int = format!(
            "__device__ double v_int(double {}, double {}) {{ {} }}",
            arguments[0], arguments[1], body,
        );
        self.gpu.kernels.gpe_potential = None;
    }
}
