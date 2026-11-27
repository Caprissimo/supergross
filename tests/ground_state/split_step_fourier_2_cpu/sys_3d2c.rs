use approx::assert_relative_eq;

use supergross::{
    AdaptiveResidualConvergence, ComponentId, Condensate, ConvergenceStatus,
    GroundStateMethod, System3D2C, closure,
};

#[test]
fn mf() {
    let mut condensate = Condensate::<System3D2C>::new(
        (6, 6, 6),
        (16.0, 16.0, 16.0),
        (1.0, 1.0),
        (1.0, 1.0),
    )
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
    condensate.set_interaction_potential(
        ComponentId::First,
        closure!(move |(n1, n2), _t| { g11 * n1 + g12 * n2 }),
    );
    condensate.set_interaction_potential(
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
        check_interval: dt,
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

    // arXiv:0904.3131, Table 2
    let chemical_potential_reference = 2.065018;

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
