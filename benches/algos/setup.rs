use supergross::{
    ComponentId, Condensate1D1C, Condensate1D2C, Condensate2D1C,
    Condensate2D2C, Condensate3D1C, Condensate3D2C, CondensateConfig1D1C,
    CondensateConfig1D2C, CondensateConfig2D1C, CondensateConfig2D2C,
    CondensateConfig3D1C, CondensateConfig3D2C, closure,
};

const LENGTH: f64 = 20.0;
const NORMALIZATION: f64 = 1.0;
const MASS: f64 = 1.0;

pub(super) fn setup_1d1c(npow: u32) -> Condensate1D1C {
    let mut condensate = Condensate1D1C::new(CondensateConfig1D1C {
        grid_points_log2: npow,
        length: LENGTH,
        normalization: NORMALIZATION,
        mass: MASS,
    })
    .unwrap();

    condensate.set_trap(closure!(|x, _t| 0.5 * x * x));
    condensate.set_interaction_gp(closure!(|n, _t| n));
    condensate
        .initialize_psi(closure!(|x| (-0.5 * x * x).exp()))
        .unwrap();

    condensate
}

pub(super) fn setup_1d1c_moving(npow: u32) -> Condensate1D1C {
    let mut condensate = setup_1d1c(npow);
    condensate.set_moving_frame(|_t| 0.1).unwrap();

    condensate
}

pub(super) fn setup_1d2c(npow: u32) -> Condensate1D2C {
    let mut condensate = Condensate1D2C::new(CondensateConfig1D2C {
        grid_points_log2: npow,
        length: LENGTH,
        normalization: (NORMALIZATION, NORMALIZATION),
        mass: (MASS, MASS),
    })
    .unwrap();

    for component in [ComponentId::First, ComponentId::Second] {
        condensate.set_trap(component, closure!(|x, _t| 0.5 * x * x));
        condensate
            .set_interaction_gp(component, closure!(|(n1, n2), _t| n1 + n2));
        condensate
            .initialize_psi(component, closure!(|x| (-0.5 * x * x).exp()))
            .unwrap();
    }

    condensate
}

pub(super) fn setup_1d2c_moving(npow: u32) -> Condensate1D2C {
    let mut condensate = setup_1d2c(npow);
    condensate.set_moving_frame(|_t| 0.1).unwrap();

    condensate
}

pub(super) fn setup_2d1c(npow: u32) -> Condensate2D1C {
    let mut condensate = Condensate2D1C::new(CondensateConfig2D1C {
        grid_points_log2: (npow, npow),
        lengths: (LENGTH, LENGTH),
        normalization: NORMALIZATION,
        mass: MASS,
    })
    .unwrap();

    condensate.set_trap(closure!(|(x, y), _t| 0.5 * (x * x + y * y)));
    condensate.set_interaction_gp(closure!(|n, _t| n));
    condensate
        .initialize_psi(closure!(|(x, y)| (-0.5 * (x * x + y * y)).exp()))
        .unwrap();

    condensate
}

pub(super) fn setup_2d1c_rotating(npow: u32) -> Condensate2D1C {
    let mut condensate = setup_2d1c(npow);
    condensate.set_rotating_frame(|_t| 0.1).unwrap();

    condensate
}

pub(super) fn setup_2d2c(npow: u32) -> Condensate2D2C {
    let mut condensate = Condensate2D2C::new(CondensateConfig2D2C {
        grid_points_log2: (npow, npow),
        lengths: (LENGTH, LENGTH),
        normalization: (NORMALIZATION, NORMALIZATION),
        mass: (MASS, MASS),
    })
    .unwrap();

    for component in [ComponentId::First, ComponentId::Second] {
        condensate
            .set_trap(component, closure!(|(x, y), _t| 0.5 * (x * x + y * y)));
        condensate
            .set_interaction_gp(component, closure!(|(n1, n2), _t| n1 + n2));
        condensate
            .initialize_psi(
                component,
                closure!(|(x, y)| (-0.5 * (x * x + y * y)).exp()),
            )
            .unwrap();
    }

    condensate
}

pub(super) fn setup_2d2c_rotating(npow: u32) -> Condensate2D2C {
    let mut condensate = setup_2d2c(npow);
    condensate.set_rotating_frame(|_t| 0.1).unwrap();

    condensate
}

pub(super) fn setup_3d1c(npow: u32) -> Condensate3D1C {
    let mut condensate = Condensate3D1C::new(CondensateConfig3D1C {
        grid_points_log2: (npow, npow, npow),
        lengths: (LENGTH, LENGTH, LENGTH),
        normalization: NORMALIZATION,
        mass: MASS,
    })
    .unwrap();

    condensate
        .set_trap(closure!(|(x, y, z), _t| 0.5 * (x * x + y * y + z * z)));
    condensate.set_interaction_gp(closure!(|n, _t| n));
    condensate
        .initialize_psi(closure!(
            |(x, y, z)| (-0.5 * (x * x + y * y + z * z)).exp()
        ))
        .unwrap();

    condensate
}

pub(super) fn setup_3d1c_rotating(npow: u32) -> Condensate3D1C {
    let mut condensate = setup_3d1c(npow);
    condensate.set_rotating_frame(|_t| (0.0, 0.0, 0.1)).unwrap();

    condensate
}

pub(super) fn setup_3d1c_ddi(npow: u32) -> Condensate3D1C {
    let mut condensate = setup_3d1c(npow);
    condensate
        .set_interaction_dipolar(|_t| 1.0, |_t| (0.0, 0.0, 1.0))
        .unwrap();

    condensate
}

pub(super) fn setup_3d2c(npow: u32) -> Condensate3D2C {
    let mut condensate = Condensate3D2C::new(CondensateConfig3D2C {
        grid_points_log2: (npow, npow, npow),
        lengths: (LENGTH, LENGTH, LENGTH),
        normalization: (NORMALIZATION, NORMALIZATION),
        mass: (MASS, MASS),
    })
    .unwrap();

    for component in [ComponentId::First, ComponentId::Second] {
        condensate.set_trap(
            component,
            closure!(|(x, y, z), _t| 0.5 * (x * x + y * y + z * z)),
        );
        condensate
            .set_interaction_gp(component, closure!(|(n1, n2), _t| n1 + n2));
        condensate
            .initialize_psi(
                component,
                closure!(|(x, y, z)| (-0.5 * (x * x + y * y + z * z)).exp()),
            )
            .unwrap();
    }

    condensate
}

pub(super) fn setup_3d2c_rotating(npow: u32) -> Condensate3D2C {
    let mut condensate = setup_3d2c(npow);
    condensate.set_rotating_frame(|_t| (0.0, 0.0, 0.1)).unwrap();

    condensate
}
