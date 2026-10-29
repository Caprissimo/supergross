use approx::assert_relative_eq;

use supergross::{
    ComponentId, Condensate, GroundStateMethod, ResidualConvergence,
    System2D2C, closure,
};

#[test]
fn ground_state_ssf2cpu() {
    let mut condensate = Condensate::<System2D2C>::new(
        (6, 6),
        (16.0, 16.0),
        (1.0, 1.0),
        (1.0, 1.0),
    )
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
            closure!(|(x, y)| (-0.5 * 0.4 * (x * x + y * y)).exp()),
        )
        .unwrap();
    condensate
        .initialize_psi(
            ComponentId::Second,
            closure!(|(x, y)| (-0.5 * 0.4 * (x * x + y * y)).exp()),
        )
        .unwrap();

    let dt = 1.0e-2;
    let max_iter = 10000;
    let convergence = Some(ResidualConvergence {
        tolerance: 1.0e-4,
        check_interval: dt,
        adaptive: true,
    });
    let method = GroundStateMethod::SplitStepFourier2Cpu {
        dt,
        max_iter,
        convergence,
    };
    condensate.set_ground_state_method(method).unwrap();
    condensate.ground_state().unwrap();

    let chemical_potential1 = condensate
        .chemical_potential(ComponentId::First, 0.0)
        .unwrap();
    let chemical_potential2 = condensate
        .chemical_potential(ComponentId::Second, 0.0)
        .unwrap();

    // arXiv:0904.3131
    let chemical_potential_reference = 2.255840;

    assert_relative_eq!(
        chemical_potential1,
        chemical_potential_reference,
        max_relative = 1.0e-4
    );
    assert_relative_eq!(
        chemical_potential2,
        chemical_potential_reference,
        max_relative = 1.0e-4
    );
}

#[cfg(feature = "cuda")]
#[test]
fn ground_state_ssf2gpu() {
    let mut condensate = Condensate::<System2D2C>::new(
        (6, 6),
        (16.0, 16.0),
        (1.0, 1.0),
        (1.0, 1.0),
    )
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
            closure!(|(x, y)| (-0.5 * 0.4 * (x * x + y * y)).exp()),
        )
        .unwrap();
    condensate
        .initialize_psi(
            ComponentId::Second,
            closure!(|(x, y)| (-0.5 * 0.4 * (x * x + y * y)).exp()),
        )
        .unwrap();

    let dt = 1.0e-2;
    let max_iter = 10000;
    let convergence = Some(ResidualConvergence {
        tolerance: 1.0e-4,
        check_interval: dt,
        adaptive: true,
    });
    let method = GroundStateMethod::SplitStepFourier2Gpu {
        dt,
        max_iter,
        convergence,
    };
    condensate.set_ground_state_method(method).unwrap();
    condensate.ground_state().unwrap();

    let chemical_potential1 = condensate
        .chemical_potential(ComponentId::First, 0.0)
        .unwrap();
    let chemical_potential2 = condensate
        .chemical_potential(ComponentId::Second, 0.0)
        .unwrap();

    // arXiv:0904.3131
    let chemical_potential_reference = 2.255840;

    assert_relative_eq!(
        chemical_potential1,
        chemical_potential_reference,
        max_relative = 1.0e-4
    );
    assert_relative_eq!(
        chemical_potential2,
        chemical_potential_reference,
        max_relative = 1.0e-4
    );
}
