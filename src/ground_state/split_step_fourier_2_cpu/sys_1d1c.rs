use crate::condensate::Condensate;
use crate::system::System1D1C;

impl Condensate<System1D1C> {
    pub(crate) fn ground_state_ssf2cpu(&mut self, dt: f64, max_iter: usize) {
        let x = &self.grid.x;
        let px = &self.grid.px;

        let psi = &mut self.comps.psi;
        let v_ext = &self.comps.v_ext;
        let v_int = &self.comps.v_int;
    }
}
