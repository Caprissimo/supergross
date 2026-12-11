use approx::{assert_abs_diff_eq, assert_relative_eq};

use supergross::{
    AdaptiveResidualConvergence, ComponentId, Condensate, CondensateConfig1D2C,
    ConstraintScalarConfig, ConvergenceStatus, GroundStateMethod, System1D2C,
    closure,
};

fn mf_condensate() -> Condensate<System1D2C> {
    let mut condensate = Condensate::<System1D2C>::new(CondensateConfig1D2C {
        grid_points_log2: 7,
        length: 16.0,
        normalization: (1.0, 1.0),
        mass: (1.0, 1.0),
    })
    .unwrap();
    condensate.set_trap(ComponentId::First, closure!(|x, _t| 0.5 * x * x));
    condensate.set_trap(ComponentId::Second, closure!(|x, _t| 0.5 * x * x));

    let g11 = 6.0;
    let g22 = 6.0;
    let g12 = 6.5484;
    condensate.set_interaction_gp(
        ComponentId::First,
        closure!(move |(n1, n2), _t| { g11 * n1 + g12 * n2 }),
    );
    condensate.set_interaction_gp(
        ComponentId::Second,
        closure!(move |(n1, n2), _t| { g22 * n2 + g12 * n1 }),
    );
    condensate.set_interaction_energy_density(closure!(move |(n1, n2), _t| {
        0.5 * g11 * n1 * n1 + 0.5 * g22 * n2 * n2 + g12 * n1 * n2
    }));

    condensate
        .initialize_psi(
            ComponentId::First,
            closure!(|x| (-0.5 * 0.4 * x * x).exp()),
        )
        .unwrap();
    condensate
        .initialize_psi(
            ComponentId::Second,
            closure!(|x| (-0.5 * 0.4 * x * x).exp()),
        )
        .unwrap();

    condensate
}

#[test]
fn mf() {
    let mut condensate = mf_condensate();
    let dt = 2.0e-2;
    let convergence = Some(AdaptiveResidualConvergence {
        tolerance: 1.0e-5,
        check_interval: 10.0 * dt,
        history_size: 32,
        step_reduction_factor: 0.5,
        max_relative_variation: 1.0e-6,
        floor_margin: 1.25,
    });
    let method = GroundStateMethod::SplitStepFourier2Cpu {
        dt,
        max_iter: 1000,
        convergence,
    };
    condensate.set_ground_state_method(method).unwrap();
    assert_eq!(
        condensate.ground_state().unwrap(),
        ConvergenceStatus::Converged
    );

    let chemical_potential1 = condensate
        .chemical_potential(ComponentId::First, 0.0)
        .unwrap();
    let chemical_potential2 = condensate
        .chemical_potential(ComponentId::Second, 0.0)
        .unwrap();

    // arXiv:0904.3131, Table 3
    let chemical_potential_reference = 3.596560;

    assert_relative_eq!(
        chemical_potential1,
        chemical_potential_reference,
        max_relative = 1.0e-5
    );
    assert_relative_eq!(
        chemical_potential2,
        chemical_potential_reference,
        max_relative = 1.0e-5
    );
}

#[test]
fn mf_mov() {
    let mut condensate = mf_condensate();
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
    let method = GroundStateMethod::SplitStepFourier2Cpu {
        dt,
        max_iter: 5000,
        convergence,
    };
    condensate.set_ground_state_method(method).unwrap();
    assert_eq!(
        condensate.ground_state().unwrap(),
        ConvergenceStatus::Converged
    );

    for component in [ComponentId::First, ComponentId::Second] {
        let momentum = condensate.momentum(component).unwrap();
        assert_relative_eq!(momentum, velocity, max_relative = 1.0e-5);
    }
}

#[test]
fn mf_mom() {
    let mut condensate = mf_condensate();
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
    let method = GroundStateMethod::SplitStepFourier2Cpu {
        dt,
        max_iter: 5000,
        convergence,
    };
    condensate.set_ground_state_method(method).unwrap();
    assert_eq!(
        condensate.ground_state().unwrap(),
        ConvergenceStatus::Converged
    );

    let momentum1 = condensate.momentum(ComponentId::First).unwrap();
    let momentum2 = condensate.momentum(ComponentId::Second).unwrap();
    let norm_sqr1 = condensate.norm_sqr(ComponentId::First).unwrap();
    let norm_sqr2 = condensate.norm_sqr(ComponentId::Second).unwrap();
    let momentum = (norm_sqr1 * momentum1 + norm_sqr2 * momentum2)
        / (norm_sqr1 + norm_sqr2);
    assert_abs_diff_eq!(momentum, target, epsilon = tolerance);
}
