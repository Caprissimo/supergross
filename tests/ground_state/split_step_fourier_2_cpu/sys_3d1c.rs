use approx::{assert_abs_diff_eq, assert_relative_eq};
use num_complex::Complex;

use supergross::{
    AdaptiveResidualConvergence, Condensate, CondensateConfig3D1C,
    ConstraintVector3Config, ConvergenceStatus, GroundStateMethod, System3D1C,
    closure,
};

#[test]
fn mf() {
    let mut condensate = Condensate::<System3D1C>::new(CondensateConfig3D1C {
        grid_points_log2: (6, 6, 6),
        lengths: (16.0, 16.0, 16.0),
        normalization: 1.0,
        mass: 1.0,
    })
    .unwrap();
    condensate
        .set_trap(closure!(|(x, y, z), _t| 0.5 * (x * x + y * y + z * z)));
    let g = 12.5484;
    condensate.set_interaction_gp(closure!(move |n, _t| g * n));
    condensate
        .set_interaction_energy_density(closure!(move |n, _t| 0.5 * g * n * n));
    condensate
        .initialize_psi(closure!(|(x, y, z)| {
            (-0.5 * 0.4 * (x * x + y * y + z * z)).exp()
        }))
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

    let chemical_potential = condensate.chemical_potential(0.0).unwrap();

    // arXiv:0904.3131, Table 2
    let chemical_potential_reference = 2.065018;

    assert_relative_eq!(
        chemical_potential,
        chemical_potential_reference,
        max_relative = 1.0e-5
    );
}

#[test]
fn mf_rot() {
    let mut condensate = Condensate::<System3D1C>::new(CondensateConfig3D1C {
        grid_points_log2: (6, 6, 5),
        lengths: (12.0, 12.0, 5.0),
        normalization: 1.0,
        mass: 1.0,
    })
    .unwrap();
    condensate.set_trap(closure!(|(x, y, z), _t| {
        0.5 * (x * x + y * y + 16.0 * z * z)
    }));
    let g = 200.0;
    condensate.set_interaction_gp(closure!(move |n, _t| g * n));
    condensate
        .set_interaction_energy_density(closure!(move |n, _t| 0.5 * g * n * n));
    condensate
        .initialize_psi(closure!(|(x, y, z)| {
            let omega = 0.4;
            let gaussian = (-0.5 * omega * (x * x + y * y + z * z)).exp();
            let scale = omega.sqrt();
            Complex::new(gaussian * (1.0 + scale * x), gaussian * scale * y)
        }))
        .unwrap();
    condensate.set_rotating_frame(|_t| (0.0, 0.0, 0.5)).unwrap();

    let dt = 5.0e-2;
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
        max_iter: 10000,
        convergence,
    };
    condensate.set_ground_state_method(method).unwrap();
    assert_eq!(
        condensate.ground_state().unwrap(),
        ConvergenceStatus::Converged
    );

    let energy = condensate.total_energy(0.0).unwrap();

    // Bao and Shen, J. Comput. Phys. 227 (2008), Table 3
    let energy_reference = 6.95925961;

    assert_relative_eq!(energy, energy_reference, max_relative = 1.0e-5);
    assert_abs_diff_eq!(
        condensate.angular_momentum_axes().unwrap().2,
        1.0,
        epsilon = 1.0e-5
    );
}

#[test]
fn mf_ang() {
    let mut condensate = Condensate::<System3D1C>::new(CondensateConfig3D1C {
        grid_points_log2: (6, 6, 6),
        lengths: (16.0, 16.0, 16.0),
        normalization: 1.0,
        mass: 1.0,
    })
    .unwrap();
    condensate
        .set_trap(closure!(|(x, y, z), _t| 0.5 * (x * x + y * y + z * z)));
    let g = 200.0;
    condensate.set_interaction_gp(closure!(move |n, _t| g * n));
    condensate
        .set_interaction_energy_density(closure!(move |n, _t| 0.5 * g * n * n));
    condensate
        .initialize_psi(closure!(|(x, y, z)| {
            let omega = 0.4;
            let gaussian = (-0.5 * omega * (x * x + y * y + z * z)).exp();
            let scale = omega.sqrt();
            Complex::new(gaussian * (1.0 + scale * x), gaussian * scale * y)
        }))
        .unwrap();

    let angular_momentum_target = (0.1, 0.2, 0.3);
    let angular_momentum_tolerance = 1.0e-5;
    condensate
        .set_ground_state_angular_momentum(ConstraintVector3Config {
            target: (
                Some(angular_momentum_target.0),
                Some(angular_momentum_target.1),
                Some(angular_momentum_target.2),
            ),
            tolerance: Some(angular_momentum_tolerance),
            penalty_strength: 1.0,
            multiplier_rate: 1.0,
        })
        .unwrap();

    let dt = 5.0e-2;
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
        max_iter: 10000,
        convergence,
    };
    condensate.set_ground_state_method(method).unwrap();
    assert_eq!(
        condensate.ground_state().unwrap(),
        ConvergenceStatus::Converged
    );

    let angular_momentum = condensate.angular_momentum_axes().unwrap();

    assert_abs_diff_eq!(
        angular_momentum.0,
        angular_momentum_target.0,
        epsilon = angular_momentum_tolerance
    );
    assert_abs_diff_eq!(
        angular_momentum.1,
        angular_momentum_target.1,
        epsilon = angular_momentum_tolerance
    );
    assert_abs_diff_eq!(
        angular_momentum.2,
        angular_momentum_target.2,
        epsilon = angular_momentum_tolerance
    );
}

#[test]
fn mf_ddi() {
    let mut condensate = Condensate::<System3D1C>::new(CondensateConfig3D1C {
        grid_points_log2: (6, 6, 6),
        lengths: (16.0, 16.0, 16.0),
        normalization: 1.0,
        mass: 1.0,
    })
    .unwrap();
    condensate.set_trap(closure!(|(x, y, z), _t| {
        0.5 * (x * x + y * y + 0.25 * z * z)
    }));
    condensate
        .set_interaction_dipolar(
            |_t| 1.0 * 4.0 * std::f64::consts::PI / 3.0,
            |_t| (0.0, 0.0, 1.0),
        )
        .unwrap();
    condensate
        .initialize_psi(closure!(|(x, y, z)| {
            (-0.5 * 0.4 * (x * x + y * y + z * z)).exp()
        }))
        .unwrap();

    let dt = 2.0e-2;
    let convergence = Some(AdaptiveResidualConvergence {
        tolerance: 1.0e-4,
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

    let chemical_potential = condensate.chemical_potential(0.0).unwrap();

    // arXiv:1506.03283, Table 3
    let chemical_potential_reference = 1.1911;

    assert_relative_eq!(
        chemical_potential,
        chemical_potential_reference,
        max_relative = 1.0e-4
    );
}
