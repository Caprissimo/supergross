use cudarc::cufft::FftDirection;
use cudarc::driver::PushKernelArg;

use crate::components::ComponentId;
use crate::condensate::Condensate;
use crate::condensate::gpu::SystemSpecGpu;
use crate::error::Result;
use crate::numerics::fft_z2z_into;
use crate::system::System2D2C;

use super::super::{ComponentObservables2D, Observables2D2C};
use super::helpers::compute_residual_gpu;

#[derive(Debug, Default, Clone, Copy)]
struct ComponentPositionQuantities {
    norm_sqr: f64,
    trap: f64,
    interaction_potential: f64,
    x: f64,
    y: f64,
    x_sqr: f64,
    y_sqr: f64,
}

#[derive(Debug, Default, Clone, Copy)]
struct PositionQuantities {
    component1: ComponentPositionQuantities,
    component2: ComponentPositionQuantities,
    interaction_energy: f64,
}

#[derive(Debug, Default, Clone, Copy)]
struct MomentumQuantities {
    norm_sqr: f64,
    px: f64,
    py: f64,
    px_sqr: f64,
    py_sqr: f64,
}

fn component_observables(
    position: ComponentPositionQuantities,
    momentum: MomentumQuantities,
    mass_inv: f64,
    residual: f64,
) -> ComponentObservables2D {
    let kinetic_energy = 0.5 * mass_inv * (momentum.px_sqr + momentum.py_sqr);
    let norm_sqr = position.norm_sqr;

    ComponentObservables2D {
        kinetic_energy,
        trap_energy: position.trap,
        chemical_potential: (kinetic_energy
            + position.trap
            + position.interaction_potential)
            / norm_sqr,
        position_axes: (position.x / norm_sqr, position.y / norm_sqr),
        position_sqr_axes: (
            position.x_sqr / norm_sqr,
            position.y_sqr / norm_sqr,
        ),
        position_sqr: (position.x_sqr + position.y_sqr) / norm_sqr,
        momentum_axes: (
            momentum.px / momentum.norm_sqr,
            momentum.py / momentum.norm_sqr,
        ),
        momentum_sqr_axes: (
            momentum.px_sqr / momentum.norm_sqr,
            momentum.py_sqr / momentum.norm_sqr,
        ),
        momentum_sqr: (momentum.px_sqr + momentum.py_sqr) / momentum.norm_sqr,
        norm_sqr,
        residual,
    }
}

impl Condensate<System2D2C> {
    pub(crate) fn observables_gpu(
        &mut self,
        time: f64,
    ) -> Result<Observables2D2C> {
        let position = self.position_quantities_gpu(time)?;
        let momentum1 = self.momentum_quantities_gpu(ComponentId::First)?;
        let momentum2 = self.momentum_quantities_gpu(ComponentId::Second)?;
        let residual1 = self.residual_gpu(ComponentId::First, time)?;
        let residual2 = self.residual_gpu(ComponentId::Second, time)?;
        let component1 = component_observables(
            position.component1,
            momentum1,
            self.comps.c1.mass_inv,
            residual1,
        );
        let component2 = component_observables(
            position.component2,
            momentum2,
            self.comps.c2.mass_inv,
            residual2,
        );

        Ok(Observables2D2C {
            total_energy: component1.kinetic_energy
                + component2.kinetic_energy
                + component1.trap_energy
                + component2.trap_energy
                + position.interaction_energy,
            interaction_energy: position.interaction_energy,
            component1,
            component2,
        })
    }

    pub(crate) fn kinetic_energy_gpu(
        &mut self,
        component: ComponentId,
    ) -> Result<f64> {
        let mass_inv = match component {
            ComponentId::First => self.comps.c1.mass_inv,
            ComponentId::Second => self.comps.c2.mass_inv,
        };
        let momentum = self.momentum_quantities_gpu(component)?;
        Ok(0.5 * mass_inv * (momentum.px_sqr + momentum.py_sqr))
    }

    pub(crate) fn trap_energy_gpu(
        &mut self,
        component: ComponentId,
        time: f64,
    ) -> Result<f64> {
        Ok(self
            .component_position_quantities_gpu(component, time)?
            .trap)
    }

    pub(crate) fn interaction_energy_gpu(&mut self, time: f64) -> Result<f64> {
        Ok(self.position_quantities_gpu(time)?.interaction_energy)
    }

    pub(crate) fn interaction_potential_integral_gpu(
        &mut self,
        component: ComponentId,
        time: f64,
    ) -> Result<f64> {
        Ok(self
            .component_position_quantities_gpu(component, time)?
            .interaction_potential)
    }

    pub(crate) fn total_energy_gpu(&mut self, time: f64) -> Result<f64> {
        let position = self.position_quantities_gpu(time)?;
        let momentum1 = self.momentum_quantities_gpu(ComponentId::First)?;
        let momentum2 = self.momentum_quantities_gpu(ComponentId::Second)?;
        Ok(
            0.5 * self.comps.c1.mass_inv
                * (momentum1.px_sqr + momentum1.py_sqr)
                + 0.5
                    * self.comps.c2.mass_inv
                    * (momentum2.px_sqr + momentum2.py_sqr)
                + position.component1.trap
                + position.component2.trap
                + position.interaction_energy,
        )
    }

    pub(crate) fn chemical_potential_gpu(
        &mut self,
        component: ComponentId,
        time: f64,
    ) -> Result<f64> {
        let position =
            self.component_position_quantities_gpu(component, time)?;
        let mass_inv = match component {
            ComponentId::First => self.comps.c1.mass_inv,
            ComponentId::Second => self.comps.c2.mass_inv,
        };
        let momentum = self.momentum_quantities_gpu(component)?;
        Ok((0.5 * mass_inv * (momentum.px_sqr + momentum.py_sqr)
            + position.trap
            + position.interaction_potential)
            / position.norm_sqr)
    }

    pub(crate) fn position_axes_gpu(
        &mut self,
        component: ComponentId,
    ) -> Result<(f64, f64)> {
        let position =
            self.component_position_quantities_gpu(component, 0.0)?;
        Ok((
            position.x / position.norm_sqr,
            position.y / position.norm_sqr,
        ))
    }

    pub(crate) fn position_sqr_axes_gpu(
        &mut self,
        component: ComponentId,
    ) -> Result<(f64, f64)> {
        let position =
            self.component_position_quantities_gpu(component, 0.0)?;
        Ok((
            position.x_sqr / position.norm_sqr,
            position.y_sqr / position.norm_sqr,
        ))
    }

    pub(crate) fn position_sqr_gpu(
        &mut self,
        component: ComponentId,
    ) -> Result<f64> {
        let position =
            self.component_position_quantities_gpu(component, 0.0)?;
        Ok((position.x_sqr + position.y_sqr) / position.norm_sqr)
    }

    pub(crate) fn momentum_axes_gpu(
        &mut self,
        component: ComponentId,
    ) -> Result<(f64, f64)> {
        let momentum = self.momentum_quantities_gpu(component)?;
        Ok((
            momentum.px / momentum.norm_sqr,
            momentum.py / momentum.norm_sqr,
        ))
    }

    pub(crate) fn momentum_sqr_axes_gpu(
        &mut self,
        component: ComponentId,
    ) -> Result<(f64, f64)> {
        let momentum = self.momentum_quantities_gpu(component)?;
        Ok((
            momentum.px_sqr / momentum.norm_sqr,
            momentum.py_sqr / momentum.norm_sqr,
        ))
    }

    pub(crate) fn momentum_sqr_gpu(
        &mut self,
        component: ComponentId,
    ) -> Result<f64> {
        let momentum = self.momentum_quantities_gpu(component)?;
        Ok((momentum.px_sqr + momentum.py_sqr) / momentum.norm_sqr)
    }

    pub(crate) fn norm_sqr_gpu(
        &mut self,
        component: ComponentId,
    ) -> Result<f64> {
        Ok(self
            .component_position_quantities_gpu(component, 0.0)?
            .norm_sqr)
    }

    pub(crate) fn residual_gpu(
        &mut self,
        component: ComponentId,
        time: f64,
    ) -> Result<f64> {
        let selected = match component {
            ComponentId::First => &self.comps.c1,
            ComponentId::Second => &self.comps.c2,
        };
        let mass_inv = selected.mass_inv;
        let target_unweighted_norm = selected.target_unweighted_norm;
        self.gpu.apply_gp_operator(
            component,
            time,
            mass_inv,
            self.grid.grid_size_inv,
            self.grid.y.size_pow,
        )?;

        let selected = match component {
            ComponentId::First => &self.gpu.comps.c1,
            ComponentId::Second => &self.gpu.comps.c2,
        };
        compute_residual_gpu(
            &selected.psi,
            &mut self.gpu.comps.workspace,
            target_unweighted_norm,
            &mut self.gpu.state,
        )
    }

    fn position_quantities_gpu(
        &mut self,
        time: f64,
    ) -> Result<PositionQuantities> {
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
                workspace.partials_mut(System2D2C::POSITION_QUANTITIES_COUNT);
            stream
                .launch_builder(position_quantities)
                .arg(&self.gpu.comps.c1.psi)
                .arg(&self.gpu.comps.c2.psi)
                .arg(&self.gpu.grid.x.pos)
                .arg(&self.gpu.grid.y.pos)
                .arg(&mut partials)
                .arg(&grid_size)
                .arg(&self.grid.y.size_pow)
                .arg(&time)
                .launch(config)?;
        }

        let quantities = workspace
            .reduce::<{ System2D2C::POSITION_QUANTITIES_COUNT }>(
                reduce_sums,
                self.grid.dxdy,
                stream,
            )?;
        let [
            norm_sqr1,
            trap1,
            interaction_potential1,
            x1,
            y1,
            x_sqr1,
            y_sqr1,
            norm_sqr2,
            trap2,
            interaction_potential2,
            x2,
            y2,
            x_sqr2,
            y_sqr2,
            interaction_energy,
        ] = quantities;
        Ok(PositionQuantities {
            component1: ComponentPositionQuantities {
                norm_sqr: norm_sqr1,
                trap: trap1,
                interaction_potential: interaction_potential1,
                x: x1,
                y: y1,
                x_sqr: x_sqr1,
                y_sqr: y_sqr1,
            },
            component2: ComponentPositionQuantities {
                norm_sqr: norm_sqr2,
                trap: trap2,
                interaction_potential: interaction_potential2,
                x: x2,
                y: y2,
                x_sqr: x_sqr2,
                y_sqr: y_sqr2,
            },
            interaction_energy,
        })
    }

    fn component_position_quantities_gpu(
        &mut self,
        component: ComponentId,
        time: f64,
    ) -> Result<ComponentPositionQuantities> {
        let position = self.position_quantities_gpu(time)?;
        Ok(match component {
            ComponentId::First => position.component1,
            ComponentId::Second => position.component2,
        })
    }

    fn momentum_quantities_gpu(
        &mut self,
        component: ComponentId,
    ) -> Result<MomentumQuantities> {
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
        let selected = match component {
            ComponentId::First => &self.gpu.comps.c1,
            ComponentId::Second => &self.gpu.comps.c2,
        };
        fft_z2z_into(
            &selected.psi,
            &mut self.gpu.comps.workspace,
            stream,
            &self.gpu.grid.fft,
            FftDirection::Forward,
        )?;
        let weight = self.grid.dxdy * self.grid.grid_size_inv;
        unsafe {
            let mut partials =
                workspace.partials_mut(System2D2C::MOMENTUM_QUANTITIES_COUNT);
            stream
                .launch_builder(momentum_quantities)
                .arg(&self.gpu.comps.workspace)
                .arg(&self.gpu.grid.x.mom)
                .arg(&self.gpu.grid.y.mom)
                .arg(&mut partials)
                .arg(&grid_size)
                .arg(&self.grid.y.size_pow)
                .launch(config)?;
        }

        let quantities = workspace
            .reduce::<{ System2D2C::MOMENTUM_QUANTITIES_COUNT }>(
                reduce_sums,
                weight,
                stream,
            )?;
        let [norm_sqr, px, py, px_sqr, py_sqr] = quantities;
        Ok(MomentumQuantities {
            norm_sqr,
            px,
            py,
            px_sqr,
            py_sqr,
        })
    }
}
