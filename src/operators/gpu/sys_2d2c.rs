use super::rotation::build_rotating_operator_2d;
use super::two_dimensions::{apply_kinetic_operator, apply_rotating_operator};
use super::{build_kinetic_operator_2d, build_kinetic_operator_complex_2d};

use cudarc::cufft::sys::double2;
use cudarc::driver::{CudaSlice, PushKernelArg};

use crate::components::ComponentId;
use crate::condensate::Condensate;
use crate::error::Result;
use crate::system::System2D2C;

impl Condensate<System2D2C> {
    pub(crate) fn build_kinetic_operator_gpu(
        &self,
        op1: (&mut CudaSlice<f64>, &mut CudaSlice<f64>),
        op2: (&mut CudaSlice<f64>, &mut CudaSlice<f64>),
        step: f64,
    ) -> Result<()> {
        build_kinetic_operator_2d(
            (&self.gpu.grid.x.mom, &self.gpu.grid.y.mom),
            op1,
            step,
            self.comps.c1.mass_inv,
            self.grid.grid_size_inv,
            &self.gpu.state.stream,
            &self.gpu.kernels.general.build_kinetic_operator,
        )?;

        build_kinetic_operator_2d(
            (&self.gpu.grid.x.mom, &self.gpu.grid.y.mom),
            op2,
            step,
            self.comps.c2.mass_inv,
            self.grid.grid_size_inv,
            &self.gpu.state.stream,
            &self.gpu.kernels.general.build_kinetic_operator,
        )
    }

    pub(crate) fn build_kinetic_operator_complex_gpu(
        &self,
        op1: (&mut CudaSlice<double2>, &mut CudaSlice<double2>),
        op2: (&mut CudaSlice<double2>, &mut CudaSlice<double2>),
        step: f64,
    ) -> Result<()> {
        build_kinetic_operator_complex_2d(
            (&self.gpu.grid.x.mom, &self.gpu.grid.y.mom),
            op1,
            step,
            self.comps.c1.mass_inv,
            self.grid.grid_size_inv,
            &self.gpu.state.stream,
            &self.gpu.kernels.general.build_kinetic_operator_complex,
        )?;

        build_kinetic_operator_complex_2d(
            (&self.gpu.grid.x.mom, &self.gpu.grid.y.mom),
            op2,
            step,
            self.comps.c2.mass_inv,
            self.grid.grid_size_inv,
            &self.gpu.state.stream,
            &self.gpu.kernels.general.build_kinetic_operator_complex,
        )
    }

    pub(crate) fn build_rotating_operator_gpu(
        &self,
        op1: (&mut CudaSlice<f64>, &mut CudaSlice<f64>),
        op2: (&mut CudaSlice<f64>, &mut CudaSlice<f64>),
        step: f64,
        omega: f64,
    ) -> Result<()> {
        let kernels = self.gpu.kernels.rotation.as_ref().unwrap();

        build_rotating_operator_2d(
            &self.grid,
            &self.gpu.grid,
            op1,
            step,
            self.comps.c1.mass_inv,
            omega,
            &self.gpu.state,
            &kernels.build_rotating_operator,
        )?;

        build_rotating_operator_2d(
            &self.grid,
            &self.gpu.grid,
            op2,
            step,
            self.comps.c2.mass_inv,
            omega,
            &self.gpu.state,
            &kernels.build_rotating_operator,
        )
    }

    pub(crate) fn build_rotating_operator_complex_gpu(
        &self,
        op1: (&mut CudaSlice<double2>, &mut CudaSlice<double2>),
        op2: (&mut CudaSlice<double2>, &mut CudaSlice<double2>),
        step: f64,
        omega: f64,
    ) -> Result<()> {
        let kernels = self.gpu.kernels.rotation.as_ref().unwrap();

        build_rotating_operator_2d(
            &self.grid,
            &self.gpu.grid,
            op1,
            step,
            self.comps.c1.mass_inv,
            omega,
            &self.gpu.state,
            &kernels.build_rotating_operator_complex,
        )?;

        build_rotating_operator_2d(
            &self.grid,
            &self.gpu.grid,
            op2,
            step,
            self.comps.c2.mass_inv,
            omega,
            &self.gpu.state,
            &kernels.build_rotating_operator_complex,
        )
    }

    pub(crate) fn apply_gp_operator_gpu(
        &mut self,
        component: ComponentId,
        time: f64,
        omega: Option<f64>,
    ) -> Result<()> {
        let gp_potential =
            self.gpu.kernels.operators.gp_potential.as_ref().unwrap();

        let mass_inv = match component {
            ComponentId::First => self.comps.c1.mass_inv,
            ComponentId::Second => self.comps.c2.mass_inv,
        };
        let selected = match component {
            ComponentId::First => &mut self.gpu.comps.c1,
            ComponentId::Second => &mut self.gpu.comps.c2,
        };
        let first = component == ComponentId::First;

        if let Some(omega) = omega {
            apply_rotating_operator(
                &mut selected.psi,
                &mut self.workspace.gpu1,
                &self.grid,
                &self.gpu.grid,
                &self.gpu.state,
                self.gpu.kernels.rotation.as_ref().unwrap(),
                mass_inv,
                omega,
            )?;
        } else {
            apply_kinetic_operator(
                &selected.psi,
                &mut self.workspace.gpu1,
                &self.grid,
                &self.gpu.grid,
                &self.gpu.state,
                &self.gpu.kernels.operators.apply_kinetic_operator,
                mass_inv,
            )?;
        }

        unsafe {
            self.gpu
                .state
                .stream
                .launch_builder(gp_potential)
                .arg(&self.gpu.comps.c1.psi)
                .arg(&self.gpu.comps.c2.psi)
                .arg(&mut self.workspace.gpu1)
                .arg(&self.gpu.grid.x.pos)
                .arg(&self.gpu.grid.y.pos)
                .arg(&time)
                .arg(&first)
                .arg(&self.grid.y.size_pow)
                .launch(self.gpu.state.launch_config)?;
        }

        Ok(())
    }
}
