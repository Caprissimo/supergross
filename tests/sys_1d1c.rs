use approx::assert_relative_eq;
use num_complex::Complex;

use supergross::{Condensate, GroundStateMethod, System1D1C};

#[test]
fn ground_state_ssf2cpu() {
    let mut condensate = Condensate::<System1D1C>::new(7, 16.0, 1.0, 1.0);
    condensate.set_trap(|x, _t| 0.5 * x * x);
    let g = 31.371;
    condensate.set_interaction_potential(move |n, _t| g * n);
    condensate.set_interaction_energy_density(move |n, _t| 0.5 * g * n * n);
    condensate
        .initialize_psi(|x| Complex::new((-0.5 * 0.4 * x * x).exp(), 0.0));

    let dt = 5.0e-3;
    let max_iter = 1000;
    let stopping = Some((1.0e-3, 100));
    let method = GroundStateMethod::SplitStepFourier2Cpu { dt, max_iter, stopping };
    condensate.set_ground_state_method(method);
    condensate.ground_state().unwrap();

    let total_energy = condensate.total_energy(0.0);

    // W. Bao and W. Tang, J. Comput. Phys. 187, 230 (2003)
    let total_energy_ref = 3.9810;

    assert_relative_eq!(
        total_energy,
        total_energy_ref,
        epsilon = 1.0e-4,
        max_relative = 1.0e-4
    );
}
