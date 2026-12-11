use approx::assert_relative_eq;
use num_complex::Complex;

use super::super::helpers::relative_l2_error;
use supergross::{
    AdaptiveResidualConvergence, Condensate, CondensateConfig1D1C,
    ConvergenceStatus, EvolveMethod, GroundStateMethod, System1D1C, closure,
};

#[test]
fn mf() {
    check_ground_state_evolution(None, 1000);
}

#[test]
fn mf_mov() {
    check_ground_state_evolution(Some(1.0), 5000);
}

fn check_ground_state_evolution(velocity: Option<f64>, max_iter: usize) {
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

    if let Some(velocity) = velocity {
        condensate.set_moving_frame(move |_| velocity).unwrap();
    }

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
        max_iter,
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
