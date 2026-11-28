use cudarc::driver::PushKernelArg;

use crate::condensate::Condensate;
use crate::error::Result;
use crate::system::System3D1C;

use super::super::Observables3D1C;
use super::helpers::compute_residual_gpu;
use super::three_dimensions::{self, MomentumQuantities};

pub(crate) const POSITION_QUANTITIES_COUNT: usize = 10;
pub(crate) const MOMENTUM_QUANTITIES_COUNT: usize = 7;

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

impl Condensate<System3D1C> {
    pub(crate) fn observables_gpu(
        &mut self,
        time: f64,
    ) -> Result<Observables3D1C> {
        let position = self.position_quantities_gpu(time)?;
        let momentum = self.momentum_quantities_gpu()?;
        let dipolar_energy = self.dipolar_energy_gpu(time)?;
        let kinetic_energy = 0.5
            * self.comps.c1.mass_inv
            * (momentum.px_sqr + momentum.py_sqr + momentum.pz_sqr);
        let total_energy = kinetic_energy
            + position.trap
            + position.interaction_energy
            + dipolar_energy.unwrap_or_default();
        let chemical_potential = (kinetic_energy
            + position.trap
            + position.interaction_potential
            + 2.0 * dipolar_energy.unwrap_or_default())
            / position.norm_sqr;
        let angular_momentum_axes =
            self.angular_momentum_axes_with_norm_gpu(position.norm_sqr)?;
        let chemical_potential_constraint =
            self.ground_state_effective_omega().map(|omega| {
                chemical_potential
                    - (omega.0 * angular_momentum_axes.0
                        + omega.1 * angular_momentum_axes.1
                        + omega.2 * angular_momentum_axes.2)
            });
        let omega = self.frame.as_ref().map(|frame| (frame.omega)(time));
        let rotation = omega.map(|omega| {
            omega.0 * angular_momentum_axes.0
                + omega.1 * angular_momentum_axes.1
                + omega.2 * angular_momentum_axes.2
        });
        let total_energy_rotating = rotation
            .map(|rotation| total_energy - rotation * position.norm_sqr);
        let residual = self.residual_with_dipolar_potential_gpu(time, omega)?;
        let residual_constraint = self
            .ground_state_effective_omega()
            .map(|omega| {
                self.residual_with_dipolar_potential_gpu(time, Some(omega))
            })
            .transpose()?;

        Ok(Observables3D1C {
            kinetic_energy,
            trap_energy: position.trap,
            interaction_energy: position.interaction_energy,
            dipolar_energy,
            total_energy,
            total_energy_rotating,
            chemical_potential: chemical_potential
                - rotation.unwrap_or_default(),
            chemical_potential_constraint,
            angular_momentum_axes,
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
            residual_constraint,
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
        let dipolar_energy = self.dipolar_energy_gpu(time)?.unwrap_or_default();
        Ok(0.5
            * self.comps.c1.mass_inv
            * (momentum.px_sqr + momentum.py_sqr + momentum.pz_sqr)
            + position.trap
            + position.interaction_energy
            + dipolar_energy)
    }

    pub(crate) fn total_energy_rotating_gpu(
        &mut self,
        time: f64,
    ) -> Result<Option<f64>> {
        let Some(frame) = &self.frame else {
            return Ok(None);
        };
        let omega = (frame.omega)(time);
        let total_energy = self.total_energy_gpu(time)?;
        let norm_sqr = self.norm_sqr_gpu()?;
        let angular_momentum_axes =
            self.angular_momentum_axes_with_norm_gpu(norm_sqr)?;
        Ok(Some(
            total_energy
                - (omega.0 * angular_momentum_axes.0
                    + omega.1 * angular_momentum_axes.1
                    + omega.2 * angular_momentum_axes.2)
                    * norm_sqr,
        ))
    }

    pub(crate) fn chemical_potential_gpu(&mut self, time: f64) -> Result<f64> {
        let omega = self.frame.as_ref().map(|frame| (frame.omega)(time));
        self.compute_chemical_potential_gpu(time, omega)
    }

    pub(crate) fn chemical_potential_constraint_gpu(
        &mut self,
        time: f64,
    ) -> Result<Option<f64>> {
        self.ground_state_effective_omega()
            .map(|omega| self.compute_chemical_potential_gpu(time, Some(omega)))
            .transpose()
    }

    fn compute_chemical_potential_gpu(
        &mut self,
        time: f64,
        omega: Option<(f64, f64, f64)>,
    ) -> Result<f64> {
        let position = self.position_quantities_gpu(time)?;
        let momentum = self.momentum_quantities_gpu()?;
        let dipolar_energy = self.dipolar_energy_gpu(time)?.unwrap_or_default();
        let chemical_potential = (0.5
            * self.comps.c1.mass_inv
            * (momentum.px_sqr + momentum.py_sqr + momentum.pz_sqr)
            + position.trap
            + position.interaction_potential
            + 2.0 * dipolar_energy)
            / position.norm_sqr;

        if let Some(omega) = omega {
            let angular_momentum_axes =
                self.angular_momentum_axes_with_norm_gpu(position.norm_sqr)?;
            Ok(chemical_potential
                - (omega.0 * angular_momentum_axes.0
                    + omega.1 * angular_momentum_axes.1
                    + omega.2 * angular_momentum_axes.2))
        } else {
            Ok(chemical_potential)
        }
    }

    pub(crate) fn dipolar_energy_gpu(
        &mut self,
        time: f64,
    ) -> Result<Option<f64>> {
        self.update_dipolar_potential_gpu(time)?;
        let Some(dipolar) = &self.dipolar_interaction else {
            return Ok(None);
        };

        let state = &mut self.gpu.state;
        let kernel = &self.gpu.kernels.dipolar.as_ref().unwrap().dipolar_energy;
        let reduce_sums = &self.gpu.kernels.general.reduce_sums;
        let grid_size = self.grid.grid_size as u32;
        let stream = &state.stream;
        let workspace = &mut state.reduction_workspace;
        let config = workspace.launch_config;
        unsafe {
            let mut partials = workspace.partials_mut(1);
            stream
                .launch_builder(kernel)
                .arg(&self.gpu.comps.c1.psi)
                .arg(&dipolar.workspace_gpu)
                .arg(&mut partials)
                .arg(&grid_size)
                .launch(config)?;
        }

        let [energy] =
            workspace.reduce::<1>(reduce_sums, self.grid.dxdydz, stream)?;
        Ok(Some(energy))
    }

    pub(crate) fn angular_momentum_axes_gpu(
        &mut self,
    ) -> Result<(f64, f64, f64)> {
        let norm_sqr = self.norm_sqr_gpu()?;
        self.angular_momentum_axes_with_norm_gpu(norm_sqr)
    }

    pub(crate) fn angular_momentum_axes_with_norm_gpu(
        &mut self,
        norm_sqr: f64,
    ) -> Result<(f64, f64, f64)> {
        three_dimensions::angular_momentum_axes(
            &self.gpu.comps.c1.psi,
            &mut self.gpu.comps.workspace,
            &self.grid,
            &self.gpu.grid,
            &mut self.gpu.state,
            &self.gpu.kernels.general,
            &self.gpu.kernels.angular_momentum_axes,
            &self.gpu.kernels.transpose_yz,
            norm_sqr,
        )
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

    pub(crate) fn residual_gpu(
        &mut self,
        time: f64,
        omega: Option<(f64, f64, f64)>,
    ) -> Result<f64> {
        self.update_dipolar_potential_gpu(time)?;
        self.residual_with_dipolar_potential_gpu(time, omega)
    }

    pub(crate) fn residual_constraint_gpu(
        &mut self,
        time: f64,
    ) -> Result<Option<f64>> {
        self.ground_state_effective_omega()
            .map(|omega| self.residual_gpu(time, Some(omega)))
            .transpose()
    }

    fn residual_with_dipolar_potential_gpu(
        &mut self,
        time: f64,
        omega: Option<(f64, f64, f64)>,
    ) -> Result<f64> {
        self.ensure_gp_potential_kernels()?;
        self.apply_gp_operator_gpu(time, omega)?;

        compute_residual_gpu(
            &self.gpu.comps.c1.psi,
            &mut self.gpu.comps.workspace,
            self.comps.c1.target_unweighted_norm,
            &mut self.gpu.state,
            &self.gpu.kernels.general,
        )
    }

    fn position_quantities_gpu(
        &mut self,
        time: f64,
    ) -> Result<PositionQuantities> {
        self.ensure_position_quantities_kernel()?;
        let position_quantities =
            self.gpu.kernels.position_quantities.as_ref().unwrap();
        let reduce_sums = &self.gpu.kernels.general.reduce_sums;
        let grid_size = self.grid.grid_size as u32;
        let stream = &self.gpu.state.stream;
        let workspace = &mut self.gpu.state.reduction_workspace;
        let config = workspace.launch_config;
        unsafe {
            let mut partials =
                workspace.partials_mut(POSITION_QUANTITIES_COUNT);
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

        let quantities = workspace.reduce::<POSITION_QUANTITIES_COUNT>(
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
        three_dimensions::momentum_quantities(
            &self.gpu.comps.c1.psi,
            &mut self.gpu.comps.workspace,
            &self.grid,
            &self.gpu.grid,
            &mut self.gpu.state,
            &self.gpu.kernels.general,
            &self.gpu.kernels.momentum_quantities,
        )
    }
}
