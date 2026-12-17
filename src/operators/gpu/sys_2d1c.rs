use super::rotation::build_rotating_operator_2d;
use super::two_dimensions::{apply_kinetic_operator, apply_rotating_operator};
use super::{build_kinetic_operator_2d, build_kinetic_operator_complex_2d};

use cudarc::cufft::sys::double2;
use cudarc::driver::{CudaSlice, PushKernelArg};

use crate::condensate::Condensate;
use crate::error::Result;
use crate::system::System2D1C;

impl Condensate<System2D1C> {
    pub(crate) fn build_kinetic_operator_gpu(
        &self,
        op: (&mut CudaSlice<f64>, &mut CudaSlice<f64>),
        step: f64,
    ) -> Result<()> {
        build_kinetic_operator_2d(
            (&self.gpu.grid.x.mom, &self.gpu.grid.y.mom),
            op,
            step,
            self.comps.c1.mass_inv,
            self.grid.grid_size_inv,
            &self.gpu.state.stream,
            &self.gpu.kernels.general.build_kinetic_operator,
        )
    }

    pub(crate) fn build_kinetic_operator_complex_gpu(
        &self,
        op: (&mut CudaSlice<double2>, &mut CudaSlice<double2>),
        step: f64,
    ) -> Result<()> {
        build_kinetic_operator_complex_2d(
            (&self.gpu.grid.x.mom, &self.gpu.grid.y.mom),
            op,
            step,
            self.comps.c1.mass_inv,
            self.grid.grid_size_inv,
            &self.gpu.state.stream,
            &self.gpu.kernels.general.build_kinetic_operator_complex,
        )
    }

    pub(crate) fn build_rotating_operator_gpu(
        &self,
        op: (&mut CudaSlice<f64>, &mut CudaSlice<f64>),
        step: f64,
        omega: f64,
    ) -> Result<()> {
        let kernels = self.gpu.kernels.rotation.as_ref().unwrap();

        build_rotating_operator_2d(
            &self.grid,
            &self.gpu.grid,
            op,
            step,
            self.comps.c1.mass_inv,
            omega,
            &self.gpu.state,
            &kernels.build_rotating_operator,
        )
    }

    pub(crate) fn build_rotating_operator_complex_gpu(
        &self,
        op: (&mut CudaSlice<double2>, &mut CudaSlice<double2>),
        step: f64,
        omega: f64,
    ) -> Result<()> {
        let kernels = self.gpu.kernels.rotation.as_ref().unwrap();

        build_rotating_operator_2d(
            &self.grid,
            &self.gpu.grid,
            op,
            step,
            self.comps.c1.mass_inv,
            omega,
            &self.gpu.state,
            &kernels.build_rotating_operator_complex,
        )
    }

    pub(crate) fn apply_gp_operator_gpu(
        &mut self,
        time: f64,
        omega: Option<f64>,
    ) -> Result<()> {
        let gp_potential =
            self.gpu.kernels.operators.gp_potential.as_ref().unwrap();

        if let Some(omega) = omega {
            apply_rotating_operator(
                &mut self.gpu.comps.c1.psi,
                &mut self.workspace.gpu1,
                &self.grid,
                &self.gpu.grid,
                &self.gpu.state,
                self.gpu.kernels.rotation.as_ref().unwrap(),
                self.comps.c1.mass_inv,
                omega,
            )?;
        } else {
            apply_kinetic_operator(
                &self.gpu.comps.c1.psi,
                &mut self.workspace.gpu1,
                &self.grid,
                &self.gpu.grid,
                &self.gpu.state,
                &self.gpu.kernels.operators.apply_kinetic_operator,
                self.comps.c1.mass_inv,
            )?;
        }

        unsafe {
            self.gpu
                .state
                .stream
                .launch_builder(gp_potential)
                .arg(&self.gpu.comps.c1.psi)
                .arg(&mut self.workspace.gpu1)
                .arg(&self.gpu.grid.x.pos)
                .arg(&self.gpu.grid.y.pos)
                .arg(&time)
                .arg(&self.grid.y.size_pow)
                .launch(self.gpu.state.launch_config)?;
        }

        Ok(())
    }
}
