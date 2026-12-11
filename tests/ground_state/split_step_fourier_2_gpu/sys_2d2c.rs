use approx::{assert_abs_diff_eq, assert_relative_eq};
use num_complex::Complex;

use supergross::{
    AdaptiveResidualConvergence, ComponentId, Condensate, CondensateConfig2D2C,
    ConstraintScalarConfig, ConvergenceStatus, GroundStateMethod, System2D2C,
    closure,
};

#[test]
fn mf() {
    let mut condensate = Condensate::<System2D2C>::new(CondensateConfig2D2C {
        grid_points_log2: (6, 6),
        lengths: (16.0, 16.0),
        normalization: (1.0, 1.0),
        mass: (1.0, 1.0),
    })
    .unwrap();
    condensate.set_trap(
        ComponentId::First,
        closure!(|(x, y), _t| 0.5 * (x * x + y * y)),
    );
    condensate.set_trap(
        ComponentId::Second,
        closure!(|(x, y), _t| 0.5 * (x * x + y * y)),
    );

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
            closure!(|(x, y)| (-0.5 * 0.4 * (x * x + y * y)).exp()),
        )
        .unwrap();
    condensate
        .initialize_psi(
            ComponentId::Second,
            closure!(|(x, y)| (-0.5 * 0.4 * (x * x + y * y)).exp()),
        )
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

    let chemical_potential1 = condensate
        .chemical_potential(ComponentId::First, 0.0)
        .unwrap();
    let chemical_potential2 = condensate
        .chemical_potential(ComponentId::Second, 0.0)
        .unwrap();

    // arXiv:0904.3131, Table 5
    let chemical_potential_reference = 2.255840;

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
fn mf_rot() {
    let mut condensate = Condensate::<System2D2C>::new(CondensateConfig2D2C {
        grid_points_log2: (7, 7),
        lengths: (20.0, 20.0),
        normalization: (1.0, 1.0),
        mass: (1.0, 1.0),
    })
    .unwrap();
    condensate.set_trap(
        ComponentId::First,
        closure!(|(x, y), _t| 0.5 * (x * x + y * y)),
    );
    condensate.set_trap(
        ComponentId::Second,
        closure!(|(x, y), _t| 0.5 * (x * x + y * y)),
    );
    condensate
        .initialize_psi(
            ComponentId::First,
            closure!(|(x, y)| {
                let omega = 0.4;
                let gaussian = (-0.5 * omega * (x * x + y * y)).exp();
                let scale = omega.sqrt();
                Complex::new(gaussian * (1.0 + scale * x), gaussian * scale * y)
            }),
        )
        .unwrap();
    condensate
        .initialize_psi(
            ComponentId::Second,
            closure!(|(x, y)| {
                let omega = 0.4;
                let gaussian = (-0.5 * omega * (x * x + y * y)).exp();
                let scale = omega.sqrt();
                Complex::new(gaussian * (1.0 + scale * x), gaussian * scale * y)
            }),
        )
        .unwrap();
    let g = 500.0;
    condensate.set_interaction_gp(
        ComponentId::First,
        closure!(move |(n1, _n2), _t| g * n1),
    );
    condensate.set_interaction_gp(
        ComponentId::Second,
        closure!(move |(_n1, n2), _t| g * n2),
    );
    condensate.set_interaction_energy_density(closure!(move |(n1, n2), _t| {
        0.5 * g * (n1 * n1 + n2 * n2)
    }));
    condensate.set_rotating_frame(|_t| 0.4).unwrap();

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
        max_iter: 20000,
        convergence,
    };
    condensate.set_ground_state_method(method).unwrap();
    assert_eq!(
        condensate.ground_state().unwrap(),
        ConvergenceStatus::Converged
    );

    let energy = condensate.total_energy_rotating(0.0).unwrap().unwrap();

    // arXiv:1703.07693, Section 8.1.
    let energy_reference = 2.0 * 8.36059;

    assert_relative_eq!(energy, energy_reference, max_relative = 1.0e-5);
    assert_abs_diff_eq!(
        condensate.angular_momentum(ComponentId::First).unwrap(),
        1.0,
        epsilon = 1.0e-5
    );
    assert_abs_diff_eq!(
        condensate.angular_momentum(ComponentId::Second).unwrap(),
        1.0,
        epsilon = 1.0e-5
    );
}

#[test]
fn mf_ang() {
    let mut condensate = Condensate::<System2D2C>::new(CondensateConfig2D2C {
        grid_points_log2: (7, 7),
        lengths: (20.0, 20.0),
        normalization: (1.0, 1.0),
        mass: (1.0, 1.0),
    })
    .unwrap();
    condensate.set_trap(
        ComponentId::First,
        closure!(|(x, y), _t| 0.5 * (x * x + y * y)),
    );
    condensate.set_trap(
        ComponentId::Second,
        closure!(|(x, y), _t| 0.5 * (x * x + y * y)),
    );
    condensate
        .initialize_psi(
            ComponentId::First,
            closure!(|(x, y)| {
                let omega = 0.4;
                let gaussian = (-0.5 * omega * (x * x + y * y)).exp();
                let scale = omega.sqrt();
                Complex::new(gaussian * (1.0 + scale * x), gaussian * scale * y)
            }),
        )
        .unwrap();
    condensate
        .initialize_psi(
            ComponentId::Second,
            closure!(|(x, y)| {
                let omega = 0.4;
                let gaussian = (-0.5 * omega * (x * x + y * y)).exp();
                let scale = omega.sqrt();
                Complex::new(gaussian * (1.0 + scale * x), gaussian * scale * y)
            }),
        )
        .unwrap();
    let g = 500.0;
    condensate.set_interaction_gp(
        ComponentId::First,
        closure!(move |(n1, _n2), _t| g * n1),
    );
    condensate.set_interaction_gp(
        ComponentId::Second,
        closure!(move |(_n1, n2), _t| g * n2),
    );
    condensate.set_interaction_energy_density(closure!(move |(n1, n2), _t| {
        0.5 * g * (n1 * n1 + n2 * n2)
    }));

    let angular_momentum_target = 0.25;
    let angular_momentum_tolerance = 1.0e-5;
    condensate
        .set_ground_state_angular_momentum(ConstraintScalarConfig {
            target: angular_momentum_target,
            tolerance: Some(angular_momentum_tolerance),
            penalty_strength: 1.0,
            multiplier_rate: 1.0,
        })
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
        max_iter: 20000,
        convergence,
    };
    condensate.set_ground_state_method(method).unwrap();
    assert_eq!(
        condensate.ground_state().unwrap(),
        ConvergenceStatus::Converged
    );

    let angular_momentum1 =
        condensate.angular_momentum(ComponentId::First).unwrap();
    let angular_momentum2 =
        condensate.angular_momentum(ComponentId::Second).unwrap();
    let norm_sqr1 = condensate.norm_sqr(ComponentId::First).unwrap();
    let norm_sqr2 = condensate.norm_sqr(ComponentId::Second).unwrap();
    let angular_momentum = (norm_sqr1 * angular_momentum1
        + norm_sqr2 * angular_momentum2)
        / (norm_sqr1 + norm_sqr2);

    assert_abs_diff_eq!(
        angular_momentum,
        angular_momentum_target,
        epsilon = angular_momentum_tolerance
    );
}
