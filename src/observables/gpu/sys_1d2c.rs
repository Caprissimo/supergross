use crate::components::ComponentId;
use crate::condensate::Condensate;
use crate::error::Result;
use crate::system::System1D2C;

use super::super::Observables1D2C;
use super::helpers::compute_residual_gpu;

impl Condensate<System1D2C> {
    pub(crate) fn observables_gpu(
        &mut self,
        _time: f64,
    ) -> Result<Observables1D2C> {
        todo!("GPU observables is not implemented")
    }

    pub(crate) fn kinetic_energy_gpu(
        &mut self,
        _component: ComponentId,
    ) -> Result<f64> {
        todo!("GPU kinetic_energy is not implemented")
    }

    pub(crate) fn trap_energy_gpu(
        &mut self,
        _component: ComponentId,
        _time: f64,
    ) -> Result<f64> {
        todo!("GPU trap_energy is not implemented")
    }

    pub(crate) fn interaction_energy_gpu(&mut self, _time: f64) -> Result<f64> {
        todo!("GPU interaction_energy is not implemented")
    }

    pub(crate) fn interaction_potential_integral_gpu(
        &mut self,
        _component: ComponentId,
        _time: f64,
    ) -> Result<f64> {
        todo!("GPU interaction_potential_integral is not implemented")
    }

    pub(crate) fn total_energy_gpu(&mut self, _time: f64) -> Result<f64> {
        todo!("GPU total_energy is not implemented")
    }

    pub(crate) fn chemical_potential_gpu(
        &mut self,
        _component: ComponentId,
        _time: f64,
    ) -> Result<f64> {
        todo!("GPU chemical_potential is not implemented")
    }

    pub(crate) fn position_gpu(
        &mut self,
        _component: ComponentId,
    ) -> Result<f64> {
        todo!("GPU position is not implemented")
    }

    pub(crate) fn position_sqr_gpu(
        &mut self,
        _component: ComponentId,
    ) -> Result<f64> {
        todo!("GPU position_sqr is not implemented")
    }

    pub(crate) fn momentum_gpu(
        &mut self,
        _component: ComponentId,
    ) -> Result<f64> {
        todo!("GPU momentum is not implemented")
    }

    pub(crate) fn momentum_sqr_gpu(
        &mut self,
        _component: ComponentId,
    ) -> Result<f64> {
        todo!("GPU momentum_sqr is not implemented")
    }

    pub(crate) fn norm_sqr_gpu(
        &mut self,
        _component: ComponentId,
    ) -> Result<f64> {
        todo!("GPU norm_sqr is not implemented")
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
}
