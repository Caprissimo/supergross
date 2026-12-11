use approx::assert_relative_eq;
use num_complex::Complex;

use super::super::helpers::relative_l2_error;
use supergross::{
    AdaptiveResidualConvergence, ComponentId, Condensate, CondensateConfig3D2C,
    ConvergenceStatus, EvolveMethod, GroundStateMethod, System3D2C, closure,
};

#[test]
fn mf() {
    let mut condensate = Condensate::<System3D2C>::new(CondensateConfig3D2C {
        grid_points_log2: (6, 6, 6),
        lengths: (16.0, 16.0, 16.0),
        normalization: (1.0, 1.0),
        mass: (1.0, 1.0),
    })
    .unwrap();
    condensate.set_trap(
        ComponentId::First,
        closure!(|(x, y, z), _t| 0.5 * (x * x + y * y + z * z)),
    );
    condensate.set_trap(
        ComponentId::Second,
        closure!(|(x, y, z), _t| 0.5 * (x * x + y * y + z * z)),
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
            closure!(|(x, y, z)| (-0.5 * 0.4 * (x * x + y * y + z * z)).exp()),
        )
        .unwrap();
    condensate
        .initialize_psi(
            ComponentId::Second,
            closure!(|(x, y, z)| (-0.5 * 0.4 * (x * x + y * y + z * z)).exp()),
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

    let components = [ComponentId::First, ComponentId::Second];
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

#[test]
fn mf_rot() {
    let mut condensate = Condensate::<System3D2C>::new(CondensateConfig3D2C {
        grid_points_log2: (6, 6, 5),
        lengths: (12.0, 12.0, 5.0),
        normalization: (1.0, 1.0),
        mass: (1.0, 1.0),
    })
    .unwrap();
    for component in [ComponentId::First, ComponentId::Second] {
        condensate.set_trap(
            component,
            closure!(|(x, y, z), _t| { 0.5 * (x * x + y * y + 16.0 * z * z) }),
        );
        condensate
            .initialize_psi(
                component,
                closure!(|(x, y, z)| {
                    let omega = 0.4;
                    let gaussian =
                        (-0.5 * omega * (x * x + y * y + z * z)).exp();
                    let scale = omega.sqrt();
                    Complex::new(
                        gaussian * (1.0 + scale * x),
                        gaussian * scale * y,
                    )
                }),
            )
            .unwrap();
    }
    let g = 200.0;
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

    let components = [ComponentId::First, ComponentId::Second];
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
