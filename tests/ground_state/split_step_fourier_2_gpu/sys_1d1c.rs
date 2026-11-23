use approx::assert_relative_eq;

use supergross::{
    Condensate, ConvergenceStatus, GroundStateMethod, ResidualConvergence,
    System1D1C, closure,
};

#[test]
fn mf() {
    let mut condensate =
        Condensate::<System1D1C>::new(7, 16.0, 1.0, 1.0).unwrap();
    condensate.set_trap(closure!(|x, _t| 0.5 * x * x));
    let g = 12.5484;
    condensate.set_interaction_potential(closure!(move |n, _t| g * n));
    condensate
        .set_interaction_energy_density(closure!(move |n, _t| 0.5 * g * n * n));
    condensate
        .initialize_psi(closure!(|x| (-0.5 * 0.4 * x * x).exp()))
        .unwrap();

    let dt = 2.0e-2;
    let convergence = Some(ResidualConvergence {
        tolerance: 1.0e-5,
        check_interval: dt,
        adaptive: true,
    });
    let method = GroundStateMethod::SplitStepFourier2Gpu {
        dt,
        max_iter: 1000,
        convergence,
    };
    condensate.set_ground_state_method(method).unwrap();
    assert_eq!(
        condensate.ground_state().unwrap(),
        ConvergenceStatus::Converged
    );

    let chemical_potential = condensate.chemical_potential(0.0).unwrap();

    // arXiv:0904.3131, Table 3
    let chemical_potential_reference = 3.596560;

    assert_relative_eq!(
        chemical_potential,
        chemical_potential_reference,
        max_relative = 1.0e-5
    );
}

#[test]
fn mf_mov() {
    let mut condensate =
        Condensate::<System1D1C>::new(7, 16.0, 1.0, 1.0).unwrap();
    condensate.set_trap(closure!(|x, _t| 0.5 * x * x));
    let g = 12.5484;
    condensate.set_interaction_potential(closure!(move |n, _t| g * n));
    condensate
        .set_interaction_energy_density(closure!(move |n, _t| 0.5 * g * n * n));
    condensate
        .initialize_psi(closure!(|x| (-0.5 * 0.4 * x * x).exp()))
        .unwrap();

    let velocity = 1.0;
    condensate.set_moving_frame(move |_| velocity).unwrap();

    let dt = 2.0e-2;
    let convergence = Some(ResidualConvergence {
        tolerance: 1.0e-5,
        check_interval: dt,
        adaptive: true,
    });
    let method = GroundStateMethod::SplitStepFourier2Gpu {
        dt,
        max_iter: 5000,
        convergence,
    };
    condensate.set_ground_state_method(method).unwrap();
    assert_eq!(
        condensate.ground_state().unwrap(),
        ConvergenceStatus::Converged
    );

    let momentum = condensate.momentum().unwrap();
    assert_relative_eq!(momentum, velocity, max_relative = 1.0e-5);
}
