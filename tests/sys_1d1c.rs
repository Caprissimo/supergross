use approx::assert_relative_eq;

use supergross::{
    Condensate, GroundStateMethod, ResidualConvergence, System1D1C,
};

#[test]
fn ground_state_ssf2cpu() {
    let mut condensate =
        Condensate::<System1D1C>::new(7, 16.0, 1.0, 1.0).unwrap();
    condensate.set_trap(|x, _t| 0.5 * x * x);
    let g = 31.371;
    condensate.set_interaction_potential(move |n, _t| g * n);
    condensate.set_interaction_energy_density(move |n, _t| 0.5 * g * n * n);
    condensate
        .initialize_psi(|x| (-0.5 * 0.4 * x * x).exp())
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

    let chemical_potential = condensate.chemical_potential(0.0);

    // arXiv:0904.3131
    let chemical_potential_reference = 6.552682;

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
        Condensate::<System1D1C>::new(7, 16.0, 1.0, 1.0).unwrap();
    condensate.set_trap(|x, _t| 0.5 * x * x);
    condensate.set_trap_gpu(
        r#"
        __device__ double v_ext(double x, double time) {
            return 0.5 * x * x;
        }
        "#,
    );
    let g = 31.371;
    condensate.set_interaction_potential(move |n, _t| g * n);
    condensate.set_interaction_potential_gpu(
        r#"
        __device__ double v_int(double n, double time) {
            double g = 31.371;
            return g * n;
        }
        "#,
    );
    condensate.set_interaction_energy_density(move |n, _t| 0.5 * g * n * n);
    condensate
        .initialize_psi(|x| (-0.5 * 0.4 * x * x).exp())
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

    let chemical_potential = condensate.chemical_potential(0.0);

    // arXiv:0904.3131
    let chemical_potential_reference = 6.552682;

    assert_relative_eq!(
        chemical_potential,
        chemical_potential_reference,
        max_relative = 1.0e-4
    );
}
