use super::super::Observables3D2C;
use super::helpers::compute_residual_gpu;
use crate::components::ComponentId;
use crate::condensate::Condensate;
use crate::error::Result;
use crate::system::System3D2C;

impl Condensate<System3D2C> {
    pub(crate) fn observables_gpu(
        &mut self,
        _time: f64,
    ) -> Result<Observables3D2C> {
        Ok(Observables3D2C::default())
    }

    pub(crate) fn kinetic_energy_gpu(
        &mut self,
        _component: ComponentId,
    ) -> Result<f64> {
        Ok(0.0)
    }

    pub(crate) fn trap_energy_gpu(
        &mut self,
        _component: ComponentId,
        _time: f64,
    ) -> Result<f64> {
        Ok(0.0)
    }

    pub(crate) fn interaction_energy_gpu(&mut self, _time: f64) -> Result<f64> {
        Ok(0.0)
    }

    pub(crate) fn interaction_potential_integral_gpu(
        &mut self,
        _component: ComponentId,
        _time: f64,
    ) -> Result<f64> {
        Ok(0.0)
    }

    pub(crate) fn total_energy_gpu(&mut self, _time: f64) -> Result<f64> {
        Ok(0.0)
    }

    pub(crate) fn chemical_potential_gpu(
        &mut self,
        _component: ComponentId,
        _time: f64,
    ) -> Result<f64> {
        Ok(0.0)
    }

    pub(crate) fn position_axes_gpu(
        &mut self,
        _component: ComponentId,
    ) -> Result<(f64, f64, f64)> {
        Ok((0.0, 0.0, 0.0))
    }

    pub(crate) fn position_sqr_axes_gpu(
        &mut self,
        _component: ComponentId,
    ) -> Result<(f64, f64, f64)> {
        Ok((0.0, 0.0, 0.0))
    }

    pub(crate) fn position_sqr_gpu(
        &mut self,
        _component: ComponentId,
    ) -> Result<f64> {
        Ok(0.0)
    }

    pub(crate) fn momentum_axes_gpu(
        &mut self,
        _component: ComponentId,
    ) -> Result<(f64, f64, f64)> {
        Ok((0.0, 0.0, 0.0))
    }

    pub(crate) fn momentum_sqr_axes_gpu(
        &mut self,
        _component: ComponentId,
    ) -> Result<(f64, f64, f64)> {
        Ok((0.0, 0.0, 0.0))
    }

    pub(crate) fn momentum_sqr_gpu(
        &mut self,
        _component: ComponentId,
    ) -> Result<f64> {
        Ok(0.0)
    }

    pub(crate) fn norm_sqr_gpu(
        &mut self,
        _component: ComponentId,
    ) -> Result<f64> {
        Ok(0.0)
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
            self.grid.z.size_pow,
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
