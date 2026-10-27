use crate::components::ComponentId;
use crate::condensate::Condensate;
use crate::error::Result;
use crate::numerics::component_norm_unweighted_gpu;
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
        compute_norm: bool,
    ) -> Result<f64> {
        if compute_norm {
            component_norm_unweighted_gpu(
                &self.gpu.comps.c1.psi,
                &mut self.gpu.comps.c1.unweighted_norm,
                self.grid.n as i32,
                &self.gpu.state.stream,
                &self.gpu.state.blas,
            )?;
            component_norm_unweighted_gpu(
                &self.gpu.comps.c2.psi,
                &mut self.gpu.comps.c2.unweighted_norm,
                self.grid.n as i32,
                &self.gpu.state.stream,
                &self.gpu.state.blas,
            )?;
        }
        let mass_inv = match component {
            ComponentId::First => self.comps.c1.mass_inv,
            ComponentId::Second => self.comps.c2.mass_inv,
        };
        self.gpu.apply_gpe_operator_into(
            component,
            time,
            mass_inv,
            self.grid.n_inv,
            (
                self.comps.c1.target_unweighted_norm,
                self.comps.c2.target_unweighted_norm,
            ),
        )?;

        let selected = match component {
            ComponentId::First => &self.gpu.comps.c1,
            ComponentId::Second => &self.gpu.comps.c2,
        };
        compute_residual_gpu(
            &selected.psi,
            &mut self.gpu.comps.workspace,
            &selected.unweighted_norm.slice(..),
            &mut self.gpu.state,
        )
    }
}
