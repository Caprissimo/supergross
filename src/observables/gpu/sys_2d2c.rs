use cudarc::driver::PushKernelArg;

use crate::components::ComponentId;
use crate::condensate::Condensate;
use crate::error::Result;
use crate::system::System2D2C;

use super::super::{ComponentObservables2D, Observables2D2C};
use super::helpers::compute_residual_gpu;
use super::two_dimensions::{self, MomentumQuantities};

pub(crate) const POSITION_QUANTITIES_COUNT: usize = 15;
pub(crate) const MOMENTUM_QUANTITIES_COUNT: usize = 5;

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

fn mean_position_axes(
    position1: ComponentPositionQuantities,
    position2: ComponentPositionQuantities,
) -> (f64, f64) {
    let norm_sqr = position1.norm_sqr + position2.norm_sqr;
    (
        (position1.x + position2.x) / norm_sqr,
        (position1.y + position2.y) / norm_sqr,
    )
}

fn mean_momentum_axes(
    momentum1: MomentumQuantities,
    momentum2: MomentumQuantities,
) -> (f64, f64) {
    let norm_sqr = momentum1.norm_sqr + momentum2.norm_sqr;
    (
        (momentum1.px + momentum2.px) / norm_sqr,
        (momentum1.py + momentum2.py) / norm_sqr,
    )
}

fn component_observables(
    position: ComponentPositionQuantities,
    momentum: MomentumQuantities,
    mass_inv: f64,
    residual: f64,
    residual_constraint: Option<f64>,
    angular_momentum: f64,
    omega: f64,
    constraint_omega: Option<f64>,
) -> ComponentObservables2D {
    let kinetic_energy = 0.5 * mass_inv * (momentum.px_sqr + momentum.py_sqr);
    let norm_sqr = position.norm_sqr;
    let chemical_potential =
        (kinetic_energy + position.trap + position.interaction_potential)
            / norm_sqr;

    ComponentObservables2D {
        kinetic_energy,
        angular_momentum,
        trap_energy: position.trap,
        chemical_potential: chemical_potential - omega * angular_momentum,
        chemical_potential_constraint: constraint_omega
            .map(|omega| chemical_potential - omega * angular_momentum),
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
        residual_constraint,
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
        let omega = self.frame.as_ref().map(|frame| (frame.omega)(time));
        let constraint_omega = self.ground_state_effective_omega();
        let residual1 = self.residual_gpu(ComponentId::First, time, omega)?;
        let residual2 = self.residual_gpu(ComponentId::Second, time, omega)?;
        let angular_momentum_integral1 =
            self.angular_momentum_with_norm_gpu(ComponentId::First, 1.0)?;
        let angular_momentum_integral2 =
            self.angular_momentum_with_norm_gpu(ComponentId::Second, 1.0)?;
        let component1 = component_observables(
            position.component1,
            momentum1,
            self.comps.c1.mass_inv,
            residual1,
            self.residual_constraint_gpu(ComponentId::First, time)?,
            angular_momentum_integral1 / position.component1.norm_sqr,
            omega.unwrap_or(0.0),
            constraint_omega,
        );
        let component2 = component_observables(
            position.component2,
            momentum2,
            self.comps.c2.mass_inv,
            residual2,
            self.residual_constraint_gpu(ComponentId::Second, time)?,
            angular_momentum_integral2 / position.component2.norm_sqr,
            omega.unwrap_or(0.0),
            constraint_omega,
        );

        let total_energy = component1.kinetic_energy
            + component2.kinetic_energy
            + component1.trap_energy
            + component2.trap_energy
            + position.interaction_energy;

        let angular_momentum_integral =
            angular_momentum_integral1 + angular_momentum_integral2;
        Ok(Observables2D2C {
            total_energy,
            total_energy_rotating: omega
                .map(|omega| total_energy - omega * angular_momentum_integral),
            mean_angular_momentum: angular_momentum_integral
                / (component1.norm_sqr + component2.norm_sqr),
            mean_position_axes: mean_position_axes(
                position.component1,
                position.component2,
            ),
            mean_momentum_axes: mean_momentum_axes(momentum1, momentum2),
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

    pub(crate) fn total_energy_rotating_gpu(
        &mut self,
        time: f64,
    ) -> Result<Option<f64>> {
        let Some(frame) = &self.frame else {
            return Ok(None);
        };
        let omega = (frame.omega)(time);
        let total_energy = self.total_energy_gpu(time)?;
        let angular_momentum1 =
            self.angular_momentum_gpu(ComponentId::First)?;
        let angular_momentum2 =
            self.angular_momentum_gpu(ComponentId::Second)?;
        Ok(Some(
            total_energy
                - omega
                    * (self.norm_sqr_gpu(ComponentId::First)?
                        * angular_momentum1
                        + self.norm_sqr_gpu(ComponentId::Second)?
                            * angular_momentum2),
        ))
    }

    pub(crate) fn angular_momentum_gpu(
        &mut self,
        component: ComponentId,
    ) -> Result<f64> {
        let norm_sqr = self.norm_sqr_gpu(component)?;
        self.angular_momentum_with_norm_gpu(component, norm_sqr)
    }

    pub(crate) fn mean_angular_momentum_normalized_gpu(
        &mut self,
    ) -> Result<f64> {
        let norm_sqr =
            self.comps.c1.normalization + self.comps.c2.normalization;
        self.mean_angular_momentum_with_norm_gpu(norm_sqr)
    }

    pub(crate) fn mean_angular_momentum_gpu(&mut self) -> Result<f64> {
        let position = self.position_quantities_gpu(0.0)?;
        let norm_sqr =
            position.component1.norm_sqr + position.component2.norm_sqr;
        self.mean_angular_momentum_with_norm_gpu(norm_sqr)
    }

    fn mean_angular_momentum_with_norm_gpu(
        &mut self,
        norm_sqr: f64,
    ) -> Result<f64> {
        Ok(
            self.angular_momentum_with_norm_gpu(ComponentId::First, norm_sqr)?
                + self.angular_momentum_with_norm_gpu(
                    ComponentId::Second,
                    norm_sqr,
                )?,
        )
    }

    fn angular_momentum_with_norm_gpu(
        &mut self,
        component: ComponentId,
        norm_sqr: f64,
    ) -> Result<f64> {
        let selected = match component {
            ComponentId::First => &self.gpu.comps.c1,
            ComponentId::Second => &self.gpu.comps.c2,
        };
        two_dimensions::angular_momentum(
            &selected.psi,
            &mut self.workspace.gpu1,
            &self.grid,
            &self.gpu.grid,
            &mut self.gpu.state,
            &self.gpu.kernels.general,
            &self.gpu.kernels.angular_momentum,
            norm_sqr,
        )
    }

    pub(crate) fn chemical_potential_gpu(
        &mut self,
        component: ComponentId,
        time: f64,
    ) -> Result<f64> {
        let omega = self.frame.as_ref().map(|frame| (frame.omega)(time));
        self.compute_chemical_potential_gpu(component, time, omega)
    }

    pub(crate) fn chemical_potential_constraint_gpu(
        &mut self,
        component: ComponentId,
        time: f64,
    ) -> Result<Option<f64>> {
        self.ground_state_effective_omega()
            .map(|omega| {
                self.compute_chemical_potential_gpu(
                    component,
                    time,
                    Some(omega),
                )
            })
            .transpose()
    }

    fn compute_chemical_potential_gpu(
        &mut self,
        component: ComponentId,
        time: f64,
        omega: Option<f64>,
    ) -> Result<f64> {
        let position =
            self.component_position_quantities_gpu(component, time)?;
        let mass_inv = match component {
            ComponentId::First => self.comps.c1.mass_inv,
            ComponentId::Second => self.comps.c2.mass_inv,
        };
        let momentum = self.momentum_quantities_gpu(component)?;
        let chemical_potential =
            (0.5 * mass_inv * (momentum.px_sqr + momentum.py_sqr)
                + position.trap
                + position.interaction_potential)
                / position.norm_sqr;
        if let Some(omega) = omega {
            Ok(chemical_potential
                - omega
                    * self.angular_momentum_with_norm_gpu(
                        component,
                        position.norm_sqr,
                    )?)
        } else {
            Ok(chemical_potential)
        }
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

    pub(crate) fn mean_position_axes_gpu(&mut self) -> Result<(f64, f64)> {
        let position = self.position_quantities_gpu(0.0)?;
        Ok(mean_position_axes(position.component1, position.component2))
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

    pub(crate) fn mean_momentum_axes_gpu(&mut self) -> Result<(f64, f64)> {
        let momentum1 = self.momentum_quantities_gpu(ComponentId::First)?;
        let momentum2 = self.momentum_quantities_gpu(ComponentId::Second)?;
        Ok(mean_momentum_axes(momentum1, momentum2))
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
        omega: Option<f64>,
    ) -> Result<f64> {
        self.ensure_gp_potential_kernels()?;
        let selected = match component {
            ComponentId::First => &self.comps.c1,
            ComponentId::Second => &self.comps.c2,
        };
        let target_unweighted_norm = selected.target_unweighted_norm;
        self.apply_gp_operator_gpu(component, time, omega)?;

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
        self.ground_state_effective_omega()
            .map(|omega| self.residual_gpu(component, time, Some(omega)))
            .transpose()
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
                .arg(&self.gpu.grid.y.pos)
                .arg(&mut partials)
                .arg(&grid_size)
                .arg(&self.grid.y.size_pow)
                .arg(&time)
                .launch(config)?;
        }

        let quantities = workspace.reduce::<POSITION_QUANTITIES_COUNT>(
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
        let selected = match component {
            ComponentId::First => &self.gpu.comps.c1,
            ComponentId::Second => &self.gpu.comps.c2,
        };
        two_dimensions::momentum_quantities(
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
