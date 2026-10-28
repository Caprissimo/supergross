use cudarc::cufft::FftDirection;
use cudarc::driver::PushKernelArg;

use crate::components::ComponentId;
use crate::condensate::Condensate;
use crate::condensate::gpu::SystemSpecGpu;
use crate::error::Result;
use crate::numerics::fft_z2z_into;
use crate::system::System1D2C;

use super::super::{ComponentObservables1D, Observables1D2C};
use super::helpers::compute_residual_gpu;

#[derive(Debug, Default, Clone, Copy)]
struct ComponentPositionQuantities {
    norm_sqr: f64,
    trap: f64,
    interaction_potential: f64,
    x: f64,
    x_sqr: f64,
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
    momentum_integral: f64,
    momentum_sqr_integral: f64,
}

fn component_observables(
    position: ComponentPositionQuantities,
    momentum: MomentumQuantities,
    mass_inv: f64,
    residual: f64,
) -> ComponentObservables1D {
    let kinetic_energy = 0.5 * mass_inv * momentum.momentum_sqr_integral;
    let norm_sqr = position.norm_sqr;

    ComponentObservables1D {
        kinetic_energy,
        trap_energy: position.trap,
        chemical_potential: (kinetic_energy
            + position.trap
            + position.interaction_potential)
            / norm_sqr,
        position: position.x / norm_sqr,
        position_sqr: position.x_sqr / norm_sqr,
        momentum: momentum.momentum_integral / momentum.norm_sqr,
        momentum_sqr: momentum.momentum_sqr_integral / momentum.norm_sqr,
        norm_sqr,
        residual,
    }
}

impl Condensate<System1D2C> {
    pub(crate) fn observables_gpu(
        &mut self,
        time: f64,
    ) -> Result<Observables1D2C> {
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

        Ok(Observables1D2C {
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
        Ok(0.5 * mass_inv * momentum.momentum_sqr_integral)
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
            0.5 * self.comps.c1.mass_inv * momentum1.momentum_sqr_integral
                + 0.5
                    * self.comps.c2.mass_inv
                    * momentum2.momentum_sqr_integral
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
        Ok((0.5 * mass_inv * momentum.momentum_sqr_integral
            + position.trap
            + position.interaction_potential)
            / position.norm_sqr)
    }

    pub(crate) fn position_gpu(
        &mut self,
        component: ComponentId,
    ) -> Result<f64> {
        let position =
            self.component_position_quantities_gpu(component, 0.0)?;
        Ok(position.x / position.norm_sqr)
    }

    pub(crate) fn position_sqr_gpu(
        &mut self,
        component: ComponentId,
    ) -> Result<f64> {
        let position =
            self.component_position_quantities_gpu(component, 0.0)?;
        Ok(position.x_sqr / position.norm_sqr)
    }

    pub(crate) fn momentum_gpu(
        &mut self,
        component: ComponentId,
    ) -> Result<f64> {
        let momentum = self.momentum_quantities_gpu(component)?;
        Ok(momentum.momentum_integral / momentum.norm_sqr)
    }

    pub(crate) fn momentum_sqr_gpu(
        &mut self,
        component: ComponentId,
    ) -> Result<f64> {
        let momentum = self.momentum_quantities_gpu(component)?;
        Ok(momentum.momentum_sqr_integral / momentum.norm_sqr)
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
        self.gpu.apply_gp_operator_into(
            component,
            time,
            mass_inv,
            self.grid.grid_size_inv,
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
                workspace.partials_mut(System1D2C::POSITION_QUANTITIES_COUNT);
            stream
                .launch_builder(position_quantities)
                .arg(&self.gpu.comps.c1.psi)
                .arg(&self.gpu.comps.c2.psi)
                .arg(&self.gpu.grid.x.pos)
                .arg(&mut partials)
                .arg(&grid_size)
                .arg(&time)
                .launch(config)?;
        }

        let quantities = workspace
            .reduce::<{ System1D2C::POSITION_QUANTITIES_COUNT }>(
                reduce_sums,
                self.grid.x.spacing,
                stream,
            )?;
        let [
            norm_sqr1,
            trap1,
            interaction_potential1,
            x1,
            x_sqr1,
            norm_sqr2,
            trap2,
            interaction_potential2,
            x2,
            x_sqr2,
            interaction_energy,
        ] = quantities;
        Ok(PositionQuantities {
            component1: ComponentPositionQuantities {
                norm_sqr: norm_sqr1,
                trap: trap1,
                interaction_potential: interaction_potential1,
                x: x1,
                x_sqr: x_sqr1,
            },
            component2: ComponentPositionQuantities {
                norm_sqr: norm_sqr2,
                trap: trap2,
                interaction_potential: interaction_potential2,
                x: x2,
                x_sqr: x_sqr2,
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
        let weight = self.grid.x.spacing * self.grid.grid_size_inv;
        unsafe {
            let mut partials =
                workspace.partials_mut(System1D2C::MOMENTUM_QUANTITIES_COUNT);
            stream
                .launch_builder(momentum_quantities)
                .arg(&self.gpu.comps.workspace)
                .arg(&self.gpu.grid.x.mom)
                .arg(&mut partials)
                .arg(&grid_size)
                .launch(config)?;
        }

        let quantities = workspace
            .reduce::<{ System1D2C::MOMENTUM_QUANTITIES_COUNT }>(
                reduce_sums,
                weight,
                stream,
            )?;
        let [norm_sqr, momentum_integral, momentum_sqr_integral] = quantities;
        Ok(MomentumQuantities {
            norm_sqr,
            momentum_integral,
            momentum_sqr_integral,
        })
    }
}
