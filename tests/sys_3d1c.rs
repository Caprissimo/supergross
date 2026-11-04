use approx::assert_relative_eq;

use supergross::{
    Condensate, GroundStateMethod, ResidualConvergence, System3D1C, closure,
};

#[test]
fn ground_state_ssf2cpu() {
    let mut condensate =
        Condensate::<System3D1C>::new((5, 5, 5), (16.0, 16.0, 16.0), 1.0, 1.0)
            .unwrap();
    condensate
        .set_trap(closure!(|(x, y, z), _t| 0.5 * (x * x + y * y + z * z)));
    let g = 12.5484;
    condensate.set_interaction_potential(closure!(move |n, _t| g * n));
    condensate
        .set_interaction_energy_density(closure!(move |n, _t| 0.5 * g * n * n));
    condensate
        .initialize_psi(closure!(|(x, y, z)| {
            (-0.5 * 0.4 * (x * x + y * y + z * z)).exp()
        }))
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

    let chemical_potential = condensate.chemical_potential(0.0).unwrap();

    // arXiv:0904.3131
    let chemical_potential_reference = 2.065018;

    assert_relative_eq!(
        chemical_potential,
        chemical_potential_reference,
        max_relative = 1.0e-4
    );
}

#[test]
fn ground_state_ddi_ssf2cpu() {
    let mut condensate =
        Condensate::<System3D1C>::new((5, 5, 5), (16.0, 16.0, 16.0), 1.0, 1.0)
            .unwrap();
    condensate.set_trap(closure!(|(x, y, z), _t| {
        0.5 * (x * x + y * y + 0.25 * z * z)
    }));
    condensate
        .set_dipolar_interaction(
            |_t| 1.0 * 4.0 * std::f64::consts::PI / 3.0,
            |_t| (0.0, 0.0, 1.0),
        )
        .unwrap();
    condensate
        .initialize_psi(closure!(|(x, y, z)| {
            (-0.5 * 0.4 * (x * x + y * y + z * z)).exp()
        }))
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

    let chemical_potential = condensate.chemical_potential(0.0).unwrap();

    // arXiv:1506.03283
    let chemical_potential_reference = 1.1911;

    assert_relative_eq!(
        chemical_potential,
        chemical_potential_reference,
        max_relative = 1.0e-4
    );
}

#[cfg(feature = "cuda")]
#[test]
fn ground_state_ssf2gpu() {
    let mut condensate =
        Condensate::<System3D1C>::new((5, 5, 5), (16.0, 16.0, 16.0), 1.0, 1.0)
            .unwrap();
    condensate
        .set_trap(closure!(|(x, y, z), _t| 0.5 * (x * x + y * y + z * z)));
    let g = 12.5484;
    condensate.set_interaction_potential(closure!(move |n, _t| g * n));
    condensate
        .set_interaction_energy_density(closure!(move |n, _t| 0.5 * g * n * n));
    condensate
        .initialize_psi(closure!(|(x, y, z)| {
            (-0.5 * 0.4 * (x * x + y * y + z * z)).exp()
        }))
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

    let chemical_potential = condensate.chemical_potential(0.0).unwrap();

    // arXiv:0904.3131
    let chemical_potential_reference = 2.065018;

    assert_relative_eq!(
        chemical_potential,
        chemical_potential_reference,
        max_relative = 1.0e-4
    );
}

#[cfg(feature = "cuda")]
#[test]
fn ground_state_ddi_ssf2gpu() {
    let mut condensate =
        Condensate::<System3D1C>::new((5, 5, 5), (16.0, 16.0, 16.0), 1.0, 1.0)
            .unwrap();
    condensate.set_trap(closure!(|(x, y, z), _t| {
        0.5 * (x * x + y * y + 0.25 * z * z)
    }));
    condensate
        .set_dipolar_interaction(
            |_t| 1.0 * 4.0 * std::f64::consts::PI / 3.0,
            |_t| (0.0, 0.0, 1.0),
        )
        .unwrap();
    condensate
        .initialize_psi(closure!(|(x, y, z)| {
            (-0.5 * 0.4 * (x * x + y * y + z * z)).exp()
        }))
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

    let chemical_potential = condensate.chemical_potential(0.0).unwrap();

    // arXiv:1506.03283
    let chemical_potential_reference = 1.1911;

    assert_relative_eq!(
        chemical_potential,
        chemical_potential_reference,
        max_relative = 1.0e-4
    );
}
