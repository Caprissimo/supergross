use super::helpers::compute_residual;
use crate::components::ComponentId;
use crate::condensate::Condensate;
use crate::system::System3D2C;

impl Condensate<System3D2C> {
    pub(crate) fn residual_cpu(
        &mut self,
        component: ComponentId,
        time: f64,
    ) -> f64 {
        self.apply_gp_operator(component, time);
        let psi = match component {
            ComponentId::First => &self.comps.c1.psi,
            ComponentId::Second => &self.comps.c2.psi,
        };
        let h_psi = &mut self.comps.workspace;
        compute_residual(psi, h_psi, self.grid.dxdydz)
    }
}
