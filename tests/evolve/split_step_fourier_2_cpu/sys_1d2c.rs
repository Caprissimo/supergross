use approx::assert_relative_eq;
use num_complex::Complex;

use super::super::helpers::relative_l2_error;
use supergross::{
    AdaptiveResidualConvergence, ComponentId, Condensate, CondensateConfig1D2C,
    ConvergenceStatus, EvolveMethod, GroundStateMethod, System1D2C, closure,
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
    let mut condensate = Condensate::<System1D2C>::new(CondensateConfig1D2C {
        grid_points_log2: 7,
        length: 16.0,
        normalization: (1.0, 0.8),
        mass: (1.0, 1.5),
    })
    .unwrap();
    let components = [ComponentId::First, ComponentId::Second];
    for component in components {
        condensate.set_trap(component, closure!(|x, _t| 0.5 * x * x));
    }

    let g11 = 6.0;
    let g22 = 4.0;
    let g12 = 2.0;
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

    let initial = components.map(|component| {
        (
            condensate.chemical_potential(component, 0.0).unwrap(),
            condensate.order_parameter_owned(component).unwrap(),
            condensate.norm_sqr(component).unwrap(),
        )
    });

    let dt = 1.0e-3;
    let num_iter = 1000;
    let time = dt * num_iter as f64;
    let evolve_method = EvolveMethod::SplitStepFourier2Cpu { dt, num_iter };
    condensate.set_evolve_method(evolve_method).unwrap();
    condensate.evolve().unwrap();

    for (component, (chemical_potential, mut psi_expected, norm_sqr_initial)) in
        components.into_iter().zip(initial)
    {
        let phase = Complex::from_polar(1.0, -chemical_potential * time);
        psi_expected.mapv_inplace(|psi| phase * psi);
        let error = relative_l2_error(
            condensate.order_parameter(component).unwrap(),
            psi_expected.view(),
        );

        assert!(
            error < 1.0e-4,
            "relative wavefunction error for {component:?}: {error:e}"
        );
        assert_relative_eq!(
            condensate.norm_sqr(component).unwrap(),
            norm_sqr_initial,
            max_relative = 1.0e-12
        );
    }
    assert_relative_eq!(condensate.real_time(), time, max_relative = 1.0e-12);
}
