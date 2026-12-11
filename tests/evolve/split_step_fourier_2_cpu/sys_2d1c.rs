use approx::assert_relative_eq;
use num_complex::Complex;

use super::super::helpers::relative_l2_error;
use supergross::{
    AdaptiveResidualConvergence, Condensate, CondensateConfig2D1C,
    ConvergenceStatus, EvolveMethod, GroundStateMethod, System2D1C, closure,
};

#[test]
fn mf() {
    let mut condensate = Condensate::<System2D1C>::new(CondensateConfig2D1C {
        grid_points_log2: (6, 6),
        lengths: (16.0, 16.0),
        normalization: 1.0,
        mass: 1.0,
    })
    .unwrap();
    condensate.set_trap(closure!(|(x, y), _t| 0.5 * (x * x + y * y)));
    let g = 12.5484;
    condensate.set_interaction_gp(closure!(move |n, _t| g * n));
    condensate
        .set_interaction_energy_density(closure!(move |n, _t| 0.5 * g * n * n));
    condensate
        .initialize_psi(closure!(|(x, y)| (-0.5 * 0.4 * (x * x + y * y)).exp()))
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
    let ground_state_method = GroundStateMethod::SplitStepFourier2Cpu {
        dt,
        max_iter: 1000,
        convergence,
    };
    condensate
        .set_ground_state_method(ground_state_method)
        .unwrap();
    assert_eq!(
        condensate.ground_state().unwrap(),
        ConvergenceStatus::Converged
    );

    let chemical_potential = condensate.chemical_potential(0.0).unwrap();
    let mut psi_expected = condensate.order_parameter_owned().unwrap();
    let norm_sqr_initial = condensate.norm_sqr().unwrap();

    let dt = 1.0e-3;
    let num_iter = 1000;
    let time = dt * num_iter as f64;
    let evolve_method = EvolveMethod::SplitStepFourier2Cpu { dt, num_iter };
    condensate.set_evolve_method(evolve_method).unwrap();
    condensate.evolve().unwrap();

    let phase = Complex::from_polar(1.0, -chemical_potential * time);
    psi_expected.mapv_inplace(|psi| phase * psi);
    let error = relative_l2_error(
        condensate.order_parameter().unwrap(),
        psi_expected.view(),
    );

    assert!(error < 1.0e-4, "relative wavefunction error: {error:e}");
    assert_relative_eq!(
        condensate.norm_sqr().unwrap(),
        norm_sqr_initial,
        max_relative = 1.0e-12
    );
    assert_relative_eq!(condensate.real_time(), time, max_relative = 1.0e-12);
}

#[test]
fn mf_rot() {
    let mut condensate = Condensate::<System2D1C>::new(CondensateConfig2D1C {
        grid_points_log2: (7, 7),
        lengths: (20.0, 20.0),
        normalization: 1.0,
        mass: 1.0,
    })
    .unwrap();
    condensate.set_trap(closure!(|(x, y), _t| 0.5 * (x * x + y * y)));
    let g = 500.0;
    condensate.set_interaction_gp(closure!(move |n, _t| g * n));
    condensate
        .set_interaction_energy_density(closure!(move |n, _t| 0.5 * g * n * n));
    condensate
        .initialize_psi(closure!(|(x, y)| {
            let omega = 0.4;
            let gaussian = (-0.5 * omega * (x * x + y * y)).exp();
            let scale = omega.sqrt();
            Complex::new(gaussian * (1.0 + scale * x), gaussian * scale * y)
        }))
        .unwrap();
    condensate.set_rotating_frame(|_t| 0.4).unwrap();

    let dt = 2.0e-2;
    let convergence = Some(AdaptiveResidualConvergence {
        tolerance: 1.0e-5,
        check_interval: 10.0 * dt,
        history_size: 32,
        step_reduction_factor: 0.5,
        max_relative_variation: 1.0e-7,
        floor_margin: 1.25,
    });
    let ground_state_method = GroundStateMethod::SplitStepFourier2Cpu {
        dt,
        max_iter: 20000,
        convergence,
    };
    condensate
        .set_ground_state_method(ground_state_method)
        .unwrap();
    assert_eq!(
        condensate.ground_state().unwrap(),
        ConvergenceStatus::Converged
    );

    let chemical_potential = condensate.chemical_potential(0.0).unwrap();
    let mut psi_expected = condensate.order_parameter_owned().unwrap();
    let norm_sqr_initial = condensate.norm_sqr().unwrap();

    let dt = 1.0e-3;
    let num_iter = 1000;
    let time = dt * num_iter as f64;
    let evolve_method = EvolveMethod::SplitStepFourier2Cpu { dt, num_iter };
    condensate.set_evolve_method(evolve_method).unwrap();
    condensate.evolve().unwrap();

    let phase = Complex::from_polar(1.0, -chemical_potential * time);
    psi_expected.mapv_inplace(|psi| phase * psi);
    let error = relative_l2_error(
        condensate.order_parameter().unwrap(),
        psi_expected.view(),
    );

    assert!(error < 1.0e-4, "relative wavefunction error: {error:e}");
    assert_relative_eq!(
        condensate.norm_sqr().unwrap(),
        norm_sqr_initial,
        max_relative = 1.0e-12
    );
    assert_relative_eq!(condensate.real_time(), time, max_relative = 1.0e-12);
}
