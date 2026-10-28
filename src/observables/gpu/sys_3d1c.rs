use cudarc::cufft::FftDirection;
use cudarc::driver::PushKernelArg;

use crate::condensate::Condensate;
use crate::condensate::gpu::SystemSpecGpu;
use crate::error::Result;
use crate::numerics::fft_z2z_into;
use crate::system::System3D1C;

use super::super::Observables3D1C;
use super::helpers::compute_residual_gpu;

#[derive(Debug, Default, Clone, Copy)]
struct PositionQuantities {
    norm_sqr: f64,
    trap: f64,
    interaction_energy: f64,
    interaction_potential: f64,
    x: f64,
    y: f64,
    z: f64,
    x_sqr: f64,
    y_sqr: f64,
    z_sqr: f64,
}

#[derive(Debug, Default, Clone, Copy)]
struct MomentumQuantities {
    norm_sqr: f64,
    px: f64,
    py: f64,
    pz: f64,
    px_sqr: f64,
    py_sqr: f64,
    pz_sqr: f64,
}

impl Condensate<System3D1C> {
    pub(crate) fn observables_gpu(
        &mut self,
        time: f64,
    ) -> Result<Observables3D1C> {
        let position = self.position_quantities_gpu(time)?;
        let momentum = self.momentum_quantities_gpu()?;
        let kinetic_energy = 0.5
            * self.comps.c1.mass_inv
            * (momentum.px_sqr + momentum.py_sqr + momentum.pz_sqr);
        let total_energy =
            kinetic_energy + position.trap + position.interaction_energy;
        let chemical_potential =
            (kinetic_energy + position.trap + position.interaction_potential)
                / position.norm_sqr;
        let residual = self.residual_gpu(time)?;

        Ok(Observables3D1C {
            kinetic_energy,
            trap_energy: position.trap,
            interaction_energy: position.interaction_energy,
            total_energy,
            chemical_potential,
            position_axes: (
                position.x / position.norm_sqr,
                position.y / position.norm_sqr,
                position.z / position.norm_sqr,
            ),
            position_sqr_axes: (
                position.x_sqr / position.norm_sqr,
                position.y_sqr / position.norm_sqr,
                position.z_sqr / position.norm_sqr,
            ),
            position_sqr: (position.x_sqr + position.y_sqr + position.z_sqr)
                / position.norm_sqr,
            momentum_axes: (
                momentum.px / momentum.norm_sqr,
                momentum.py / momentum.norm_sqr,
                momentum.pz / momentum.norm_sqr,
            ),
            momentum_sqr_axes: (
                momentum.px_sqr / momentum.norm_sqr,
                momentum.py_sqr / momentum.norm_sqr,
                momentum.pz_sqr / momentum.norm_sqr,
            ),
            momentum_sqr: (momentum.px_sqr + momentum.py_sqr + momentum.pz_sqr)
                / momentum.norm_sqr,
            norm_sqr: position.norm_sqr,
            residual,
        })
    }

    pub(crate) fn kinetic_energy_gpu(&mut self) -> Result<f64> {
        let momentum = self.momentum_quantities_gpu()?;
        Ok(0.5
            * self.comps.c1.mass_inv
            * (momentum.px_sqr + momentum.py_sqr + momentum.pz_sqr))
    }

    pub(crate) fn trap_energy_gpu(&mut self, time: f64) -> Result<f64> {
        Ok(self.position_quantities_gpu(time)?.trap)
    }

    pub(crate) fn interaction_energy_gpu(&mut self, time: f64) -> Result<f64> {
        Ok(self.position_quantities_gpu(time)?.interaction_energy)
    }

    pub(crate) fn interaction_potential_integral_gpu(
        &mut self,
        time: f64,
    ) -> Result<f64> {
        Ok(self.position_quantities_gpu(time)?.interaction_potential)
    }

    pub(crate) fn total_energy_gpu(&mut self, time: f64) -> Result<f64> {
        let position = self.position_quantities_gpu(time)?;
        let momentum = self.momentum_quantities_gpu()?;
        Ok(0.5
            * self.comps.c1.mass_inv
            * (momentum.px_sqr + momentum.py_sqr + momentum.pz_sqr)
            + position.trap
            + position.interaction_energy)
    }

    pub(crate) fn chemical_potential_gpu(&mut self, time: f64) -> Result<f64> {
        let position = self.position_quantities_gpu(time)?;
        let momentum = self.momentum_quantities_gpu()?;
        Ok((0.5
            * self.comps.c1.mass_inv
            * (momentum.px_sqr + momentum.py_sqr + momentum.pz_sqr)
            + position.trap
            + position.interaction_potential)
            / position.norm_sqr)
    }

    pub(crate) fn position_axes_gpu(&mut self) -> Result<(f64, f64, f64)> {
        let position = self.position_quantities_gpu(0.0)?;
        Ok((
            position.x / position.norm_sqr,
            position.y / position.norm_sqr,
            position.z / position.norm_sqr,
        ))
    }

    pub(crate) fn position_sqr_axes_gpu(&mut self) -> Result<(f64, f64, f64)> {
        let position = self.position_quantities_gpu(0.0)?;
        Ok((
            position.x_sqr / position.norm_sqr,
            position.y_sqr / position.norm_sqr,
            position.z_sqr / position.norm_sqr,
        ))
    }

    pub(crate) fn position_sqr_gpu(&mut self) -> Result<f64> {
        let position = self.position_quantities_gpu(0.0)?;
        Ok((position.x_sqr + position.y_sqr + position.z_sqr)
            / position.norm_sqr)
    }

    pub(crate) fn momentum_axes_gpu(&mut self) -> Result<(f64, f64, f64)> {
        let momentum = self.momentum_quantities_gpu()?;
        Ok((
            momentum.px / momentum.norm_sqr,
            momentum.py / momentum.norm_sqr,
            momentum.pz / momentum.norm_sqr,
        ))
    }

    pub(crate) fn momentum_sqr_axes_gpu(&mut self) -> Result<(f64, f64, f64)> {
        let momentum = self.momentum_quantities_gpu()?;
        Ok((
            momentum.px_sqr / momentum.norm_sqr,
            momentum.py_sqr / momentum.norm_sqr,
            momentum.pz_sqr / momentum.norm_sqr,
        ))
    }

    pub(crate) fn momentum_sqr_gpu(&mut self) -> Result<f64> {
        let momentum = self.momentum_quantities_gpu()?;
        Ok((momentum.px_sqr + momentum.py_sqr + momentum.pz_sqr)
            / momentum.norm_sqr)
    }

    pub(crate) fn norm_sqr_gpu(&mut self) -> Result<f64> {
        Ok(self.position_quantities_gpu(0.0)?.norm_sqr)
    }

    pub(crate) fn residual_gpu(&mut self, time: f64) -> Result<f64> {
        self.gpu.apply_gp_operator_into(
            time,
            self.comps.c1.mass_inv,
            self.grid.grid_size_inv,
            self.grid.y.size_pow,
            self.grid.z.size_pow,
        )?;

        compute_residual_gpu(
            &self.gpu.comps.c1.psi,
            &mut self.gpu.comps.workspace,
            self.comps.c1.target_unweighted_norm,
            &mut self.gpu.state,
        )
    }

    fn position_quantities_gpu(
        &mut self,
        time: f64,
    ) -> Result<PositionQuantities> {
        self.gpu.ensure_observables()?;
        let position_quantities = &self
            .gpu
            .state
            .kernels
            .observables
            .as_ref()
            .unwrap()
            .position_quantities;
        let reduce_sums = &self.gpu.state.kernels.general.reduce_sums;
        let grid_size = self.grid.grid_size as u32;
        let stream = &self.gpu.state.stream;
        let workspace = &mut self.gpu.state.reduction_workspace;
        let config = workspace.launch_config;
        unsafe {
            let mut partials =
                workspace.partials_mut(System3D1C::POSITION_QUANTITIES_COUNT);
            stream
                .launch_builder(position_quantities)
                .arg(&self.gpu.comps.c1.psi)
                .arg(&self.gpu.grid.x.pos)
                .arg(&self.gpu.grid.y.pos)
                .arg(&self.gpu.grid.z.pos)
                .arg(&mut partials)
                .arg(&grid_size)
                .arg(&self.grid.y.size_pow)
                .arg(&self.grid.z.size_pow)
                .arg(&time)
                .launch(config)?;
        }

        let quantities = workspace
            .reduce::<{ System3D1C::POSITION_QUANTITIES_COUNT }>(
                reduce_sums,
                self.grid.dxdydz,
                stream,
            )?;
        let [
            norm_sqr,
            trap,
            interaction_energy,
            interaction_potential,
            x,
            y,
            z,
            x_sqr,
            y_sqr,
            z_sqr,
        ] = quantities;
        Ok(PositionQuantities {
            norm_sqr,
            trap,
            interaction_energy,
            interaction_potential,
            x,
            y,
            z,
            x_sqr,
            y_sqr,
            z_sqr,
        })
    }

    fn momentum_quantities_gpu(&mut self) -> Result<MomentumQuantities> {
        self.gpu.ensure_observables()?;
        let momentum_quantities = &self
            .gpu
            .state
            .kernels
            .observables
            .as_ref()
            .unwrap()
            .momentum_quantities;
        let reduce_sums = &self.gpu.state.kernels.general.reduce_sums;
        let grid_size = self.grid.grid_size as u32;
        let stream = &self.gpu.state.stream;
        let workspace = &mut self.gpu.state.reduction_workspace;
        let config = workspace.launch_config;
        fft_z2z_into(
            &self.gpu.comps.c1.psi,
            &mut self.gpu.comps.workspace,
            stream,
            &self.gpu.grid.fft,
            FftDirection::Forward,
        )?;
        let weight = self.grid.dxdydz * self.grid.grid_size_inv;
        unsafe {
            let mut partials =
                workspace.partials_mut(System3D1C::MOMENTUM_QUANTITIES_COUNT);
            stream
                .launch_builder(momentum_quantities)
                .arg(&self.gpu.comps.workspace)
                .arg(&self.gpu.grid.x.mom)
                .arg(&self.gpu.grid.y.mom)
                .arg(&self.gpu.grid.z.mom)
                .arg(&mut partials)
                .arg(&grid_size)
                .arg(&self.grid.y.size_pow)
                .arg(&self.grid.z.size_pow)
                .launch(config)?;
        }

        let quantities = workspace
            .reduce::<{ System3D1C::MOMENTUM_QUANTITIES_COUNT }>(
                reduce_sums,
                weight,
                stream,
            )?;
        let [norm_sqr, px, py, pz, px_sqr, py_sqr, pz_sqr] = quantities;
        Ok(MomentumQuantities {
            norm_sqr,
            px,
            py,
            pz,
            px_sqr,
            py_sqr,
            pz_sqr,
        })
    }
}
