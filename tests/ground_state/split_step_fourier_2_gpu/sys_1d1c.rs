use approx::{assert_abs_diff_eq, assert_relative_eq};

use supergross::{
    AdaptiveResidualConvergence, Condensate, CondensateConfig1D1C,
    ConstraintScalarConfig, ConvergenceStatus, GroundStateMethod, System1D1C,
    closure,
};

#[test]
fn mf() {
    let mut condensate = Condensate::<System1D1C>::new(CondensateConfig1D1C {
        grid_points_log2: 7,
        length: 16.0,
        normalization: 1.0,
        mass: 1.0,
    })
    .unwrap();
    condensate.set_trap(closure!(|x, _t| 0.5 * x * x));
    let g = 12.5484;
    condensate.set_interaction_gp(closure!(move |n, _t| g * n));
    condensate
        .set_interaction_energy_density(closure!(move |n, _t| 0.5 * g * n * n));
    condensate
        .initialize_psi(closure!(|x| (-0.5 * 0.4 * x * x).exp()))
        .unwrap();

    let dt = 2.0e-2;
    let convergence = Some(AdaptiveResidualConvergence {
        tolerance: 1.0e-5,
        check_interval: 10.0 * dt,
        history_size: 32,
        step_reduction_factor: 0.5,
        max_relative_variation: 1.0e-6,
        floor_margin: 1.25,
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
    let mut condensate = Condensate::<System1D1C>::new(CondensateConfig1D1C {
        grid_points_log2: 7,
        length: 16.0,
        normalization: 1.0,
        mass: 1.0,
    })
    .unwrap();
    condensate.set_trap(closure!(|x, _t| 0.5 * x * x));
    let g = 12.5484;
    condensate.set_interaction_gp(closure!(move |n, _t| g * n));
    condensate
        .set_interaction_energy_density(closure!(move |n, _t| 0.5 * g * n * n));
    condensate
        .initialize_psi(closure!(|x| (-0.5 * 0.4 * x * x).exp()))
        .unwrap();

    let velocity = 1.0;
    condensate.set_moving_frame(move |_| velocity).unwrap();

    let dt = 2.0e-2;
    let convergence = Some(AdaptiveResidualConvergence {
        tolerance: 1.0e-5,
        check_interval: 10.0 * dt,
        history_size: 32,
        step_reduction_factor: 0.5,
        max_relative_variation: 1.0e-6,
        floor_margin: 1.25,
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

#[test]
fn mf_mom() {
    let mut condensate = Condensate::<System1D1C>::new(CondensateConfig1D1C {
        grid_points_log2: 7,
        length: 16.0,
        normalization: 1.0,
        mass: 1.0,
    })
    .unwrap();
    condensate.set_trap(closure!(|x, _t| 0.5 * x * x));
    let g = 12.5484;
    condensate.set_interaction_gp(closure!(move |n, _t| g * n));
    condensate
        .set_interaction_energy_density(closure!(move |n, _t| 0.5 * g * n * n));
    condensate
        .initialize_psi(closure!(|x| (-0.5 * 0.4 * x * x).exp()))
        .unwrap();

    let target = 1.0;
    let tolerance = 1.0e-5;
    condensate
        .set_ground_state_momentum(ConstraintScalarConfig {
            target,
            tolerance: Some(tolerance),
            penalty_strength: 1.0,
            multiplier_rate: 1.0,
        })
        .unwrap();

    let dt = 2.0e-2;
    let convergence = Some(AdaptiveResidualConvergence {
        tolerance,
        check_interval: 10.0 * dt,
        history_size: 32,
        step_reduction_factor: 0.5,
        max_relative_variation: 1.0e-6,
        floor_margin: 1.25,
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
    assert_abs_diff_eq!(momentum, target, epsilon = tolerance);
}
