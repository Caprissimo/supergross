use cudarc::driver::PushKernelArg;

use crate::components::ComponentId;
use crate::condensate::Condensate;
use crate::error::Result;
use crate::system::System1D2C;

use super::super::{ComponentObservables1D, Observables1D2C};
use super::helpers::compute_residual_gpu;
use super::one_dimension::{self, MomentumQuantities};

pub(crate) const POSITION_QUANTITIES_COUNT: usize = 11;
pub(crate) const MOMENTUM_QUANTITIES_COUNT: usize = 3;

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

impl PositionQuantities {
    fn mean_position(&self) -> f64 {
        (self.component1.x + self.component2.x)
            / (self.component1.norm_sqr + self.component2.norm_sqr)
    }
}

fn mean_momentum(
    momentum1: MomentumQuantities,
    momentum2: MomentumQuantities,
) -> f64 {
    (momentum1.momentum_integral + momentum2.momentum_integral)
        / (momentum1.norm_sqr + momentum2.norm_sqr)
}

fn component_observables(
    position: ComponentPositionQuantities,
    momentum: MomentumQuantities,
    mass_inv: f64,
    residual: f64,
    residual_constraint: Option<f64>,
    velocity: f64,
    constraint_velocity: Option<f64>,
) -> ComponentObservables1D {
    let kinetic_energy = 0.5 * mass_inv * momentum.momentum_sqr_integral;
    let norm_sqr = position.norm_sqr;
    let chemical_potential_integral =
        kinetic_energy + position.trap + position.interaction_potential;

    ComponentObservables1D {
        kinetic_energy,
        trap_energy: position.trap,
        chemical_potential: (chemical_potential_integral
            - velocity * momentum.momentum_integral)
            / norm_sqr,
        chemical_potential_constraint: constraint_velocity.map(|v| {
            (chemical_potential_integral - v * momentum.momentum_integral)
                / norm_sqr
        }),
        position: position.x / norm_sqr,
        position_sqr: position.x_sqr / norm_sqr,
        momentum: momentum.momentum_integral / momentum.norm_sqr,
        momentum_sqr: momentum.momentum_sqr_integral / momentum.norm_sqr,
        norm_sqr,
        residual,
        residual_constraint,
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
        let frame_velocity =
            self.frame.as_ref().map(|frame| (frame.velocity)(time));
        let velocity = frame_velocity.unwrap_or(0.0);
        let constraint_velocity = self.ground_state_effective_velocity();
        let residual1 =
            self.residual_gpu(ComponentId::First, time, velocity)?;
        let residual2 =
            self.residual_gpu(ComponentId::Second, time, velocity)?;
        let component1 = component_observables(
            position.component1,
            momentum1,
            self.comps.c1.mass_inv,
            residual1,
            self.residual_constraint_gpu(ComponentId::First, time)?,
            velocity,
            constraint_velocity,
        );
        let component2 = component_observables(
            position.component2,
            momentum2,
            self.comps.c2.mass_inv,
            residual2,
            self.residual_constraint_gpu(ComponentId::Second, time)?,
            velocity,
            constraint_velocity,
        );

        let total_energy = component1.kinetic_energy
            + component2.kinetic_energy
            + component1.trap_energy
            + component2.trap_energy
            + position.interaction_energy;
        Ok(Observables1D2C {
            component1,
            component2,
            interaction_energy: position.interaction_energy,
            total_energy,
            total_energy_moving: frame_velocity.map(|v| {
                total_energy
                    - v * (momentum1.momentum_integral
                        + momentum2.momentum_integral)
            }),
            mean_position: position.mean_position(),
            mean_momentum: mean_momentum(momentum1, momentum2),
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

    pub(crate) fn chemical_potential_gpu(
        &mut self,
        component: ComponentId,
        time: f64,
    ) -> Result<f64> {
        let velocity = self
            .frame
            .as_ref()
            .map_or(0.0, |frame| (frame.velocity)(time));
        self.compute_chemical_potential_gpu(component, time, velocity)
    }

    pub(crate) fn chemical_potential_constraint_gpu(
        &mut self,
        component: ComponentId,
        time: f64,
    ) -> Result<Option<f64>> {
        self.ground_state_effective_velocity()
            .map(|velocity| {
                self.compute_chemical_potential_gpu(component, time, velocity)
            })
            .transpose()
    }

    fn compute_chemical_potential_gpu(
        &mut self,
        component: ComponentId,
        time: f64,
        velocity: f64,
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
            + position.interaction_potential
            - velocity * momentum.momentum_integral)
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
        velocity: f64,
    ) -> Result<f64> {
        self.ensure_gp_potential_kernels()?;
        let selected = match component {
            ComponentId::First => &self.comps.c1,
            ComponentId::Second => &self.comps.c2,
        };
        let target_unweighted_norm = selected.target_unweighted_norm;
        self.apply_gp_operator_gpu(component, time, velocity)?;

        let selected = match component {
            ComponentId::First => &self.gpu.comps.c1,
            ComponentId::Second => &self.gpu.comps.c2,
        };
        compute_residual_gpu(
            &selected.psi,
            &mut self.workspace.gpu1,
            target_unweighted_norm,
            &mut self.gpu.state,
            &self.gpu.kernels.general,
        )
    }

    pub(crate) fn residual_constraint_gpu(
        &mut self,
        component: ComponentId,
        time: f64,
    ) -> Result<Option<f64>> {
        self.ground_state_effective_velocity()
            .map(|velocity| self.residual_gpu(component, time, velocity))
            .transpose()
    }

    pub(crate) fn interaction_energy_gpu(&mut self, time: f64) -> Result<f64> {
        Ok(self.position_quantities_gpu(time)?.interaction_energy)
    }

    pub(crate) fn total_energy_gpu(&mut self, time: f64) -> Result<f64> {
        self.compute_total_energy_gpu(time, None)
    }

    pub(crate) fn total_energy_moving_gpu(
        &mut self,
        time: f64,
    ) -> Result<Option<f64>> {
        let Some(frame) = &self.frame else {
            return Ok(None);
        };
        let velocity = (frame.velocity)(time);
        Ok(Some(self.compute_total_energy_gpu(time, Some(velocity))?))
    }

    fn compute_total_energy_gpu(
        &mut self,
        time: f64,
        velocity: Option<f64>,
    ) -> Result<f64> {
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
                + position.interaction_energy
                - velocity.map_or(0.0, |v| {
                    v * (momentum1.momentum_integral
                        + momentum2.momentum_integral)
                }),
        )
    }

    pub(crate) fn mean_position_gpu(&mut self) -> Result<f64> {
        let position = self.position_quantities_gpu(0.0)?;
        Ok(position.mean_position())
    }

    pub(crate) fn mean_momentum_gpu(&mut self) -> Result<f64> {
        let momentum1 = self.momentum_quantities_gpu(ComponentId::First)?;
        let momentum2 = self.momentum_quantities_gpu(ComponentId::Second)?;
        Ok(mean_momentum(momentum1, momentum2))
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
        let mut partials = workspace.partials_mut(POSITION_QUANTITIES_COUNT);
        unsafe {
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

        let quantities = workspace.reduce::<POSITION_QUANTITIES_COUNT>(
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
        let selected = match component {
            ComponentId::First => &self.gpu.comps.c1,
            ComponentId::Second => &self.gpu.comps.c2,
        };
        one_dimension::momentum_quantities(
            &selected.psi,
            &mut self.workspace.gpu1,
            &self.grid,
            &self.gpu.grid,
            &mut self.gpu.state,
            &self.gpu.kernels.general,
            &self.gpu.kernels.momentum_quantities,
        )
    }
}
