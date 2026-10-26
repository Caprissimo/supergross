use std::sync::Arc;

use cudarc::driver::{CudaContext, CudaFunction};
use cudarc::nvrtc::compile_ptx;
use ndarray::Ix1;

use super::{GpuState, SyncState};
use crate::closure::Closure;
use crate::components::{
    ComponentId, TwoComponents, TwoComponentsGpu, copy_psi_dtoh, copy_psi_htod,
};
use crate::condensate::Condensate;
use crate::error::Result;
use crate::grid::{Grid1D, Grid1DGpu};
use crate::system::{Interaction2C, System1D2C, Trap1D};

pub struct GpuSystem1D2C {
    pub(crate) grid: Grid1DGpu,
    pub(crate) comps: TwoComponentsGpu,
    pub(crate) kernels: Kernels1D2C,
    pub(crate) state: GpuState,
}

pub(crate) struct Kernels1D2C {
    pub(crate) apply_kinetic_operator: CudaFunction,
    pub(crate) gpe_potential: Option<CudaFunction>,
}

impl Kernels1D2C {
    pub(crate) fn new(context: &Arc<CudaContext>) -> Result<Self> {
        let module = include_str!(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/kernels/operators/one_dimension.cu"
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

impl GpuSystem1D2C {
    pub(crate) fn new(
        grid: &Grid1D,
        comps: &TwoComponents<Ix1, Trap1D, Interaction2C>,
    ) -> Result<Self> {
        let n = grid.n as u32;
        let state = GpuState::new(n)?;
        let v_ext1 =
            "__device__ double v_ext1(double x, double t) { return 0.0; }"
                .into();
        let v_ext2 =
            "__device__ double v_ext2(double x, double t) { return 0.0; }"
                .into();
        let v_int1 =
            "__device__ double v_int1(double n1, double n2, double t) { return 0.0; }"
                .into();
        let v_int2 =
            "__device__ double v_int2(double n1, double n2, double t) { return 0.0; }"
                .into();
        Ok(Self {
            grid: Grid1DGpu::new(grid, &state.stream)?,
            comps: TwoComponentsGpu::new(
                comps,
                (v_ext1, v_ext2),
                (v_int1, v_int2),
                &state.stream,
            )?,
            kernels: Kernels1D2C::new(&state.context)?,
            state,
        })
    }

    pub(crate) fn ensure_gpe_potential(&mut self) -> Result<()> {
        if self.kernels.gpe_potential.is_none() {
            let source = include_str!(concat!(
                env!("CARGO_MANIFEST_DIR"),
                "/kernels/operators/sys_1d2c.cu"
            ))
            .replace("__TRAP_POTENTIAL_1__", &self.comps.c1.v_ext)
            .replace("__INTERACTION_POTENTIAL_1__", &self.comps.c1.v_int)
            .replace("__TRAP_POTENTIAL_2__", &self.comps.c2.v_ext)
            .replace("__INTERACTION_POTENTIAL_2__", &self.comps.c2.v_int);
            let ptx = compile_ptx(source)?;
            let module = self.state.context.load_module(ptx)?;
            self.kernels.gpe_potential =
                Some(module.load_function("add_gpe_potential")?);
        }

        Ok(())
    }
}

impl Condensate<System1D2C> {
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
        )?;
        copy_psi_htod(
            &self.comps.c2.psi,
            &mut self.gpu.comps.c2.psi,
            &self.gpu.state.stream,
        )
    }

    pub(crate) fn psi_dtoh(&mut self) -> Result<()> {
        copy_psi_dtoh(
            &self.gpu.comps.c1.psi,
            &mut self.comps.c1.psi,
            &self.gpu.state.stream,
        )?;
        copy_psi_dtoh(
            &self.gpu.comps.c2.psi,
            &mut self.comps.c2.psi,
            &self.gpu.state.stream,
        )
    }

    pub fn set_trap<F>(&mut self, component: ComponentId, trap: Closure<F>)
    where
        F: Fn(f64, f64) -> f64 + Send + Sync + 'static,
    {
        let (cpu, arguments, body) = trap.into_parts();
        let (comp, gpu_comp, name) = match component {
            ComponentId::First => {
                (&mut self.comps.c1, &mut self.gpu.comps.c1, "v_ext1")
            }
            ComponentId::Second => {
                (&mut self.comps.c2, &mut self.gpu.comps.c2, "v_ext2")
            }
        };
        comp.v_ext = Arc::new(cpu);
        gpu_comp.v_ext = format!(
            "__device__ double {name}(double {}, double {}) {{ {} }}",
            arguments[0], arguments[1], body,
        );
        self.gpu.kernels.gpe_potential = None;
    }

    pub fn set_interaction_potential<F>(
        &mut self,
        component: ComponentId,
        interaction_potential: Closure<F>,
    ) where
        F: Fn((f64, f64), f64) -> f64 + Send + Sync + 'static,
    {
        let (cpu, arguments, body) = interaction_potential.into_parts();
        let (comp, gpu_comp, name) = match component {
            ComponentId::First => {
                (&mut self.comps.c1, &mut self.gpu.comps.c1, "v_int1")
            }
            ComponentId::Second => {
                (&mut self.comps.c2, &mut self.gpu.comps.c2, "v_int2")
            }
        };
        comp.v_int = Arc::new(cpu);
        gpu_comp.v_int = format!(
            "__device__ double {name}(double {}, double {}, double {}) {{ {} }}",
            arguments[0], arguments[1], arguments[2], body,
        );
        self.gpu.kernels.gpe_potential = None;
    }
}
