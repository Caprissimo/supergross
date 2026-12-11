use approx::assert_relative_eq;
use num_complex::Complex;

use super::super::helpers::relative_l2_error;
use supergross::{
    AdaptiveResidualConvergence, Condensate, CondensateConfig3D1C,
    ConvergenceStatus, EvolveMethod, GroundStateMethod, System3D1C, closure,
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
    let ground_state_method = GroundStateMethod::SplitStepFourier2Gpu {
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
    let evolve_method = EvolveMethod::SplitStepFourier2Gpu { dt, num_iter };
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
        max_relative_variation: 1.0e-7,
        floor_margin: 1.25,
    });
    let ground_state_method = GroundStateMethod::SplitStepFourier2Gpu {
        dt,
        max_iter: 10000,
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
    let evolve_method = EvolveMethod::SplitStepFourier2Gpu { dt, num_iter };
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
    let ground_state_method = GroundStateMethod::SplitStepFourier2Gpu {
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
    let evolve_method = EvolveMethod::SplitStepFourier2Gpu { dt, num_iter };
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
