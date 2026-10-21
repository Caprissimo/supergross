extern "C" __global__ void normalize_component_with(
    double2* psi,
    const double* unweighted_norm,
    double target_unweighted_norm
) {
    unsigned int idx = blockIdx.x * blockDim.x + threadIdx.x;

    double factor = target_unweighted_norm / unweighted_norm[0];
    psi[idx].x *= factor;
    psi[idx].y *= factor;
}

extern "C" __global__ void build_kinetic_operator(
    const double* p,
    double* kinetic_operator,
    double step,
    double mass_inv,
    double n_inv
) {
    unsigned int idx = blockIdx.x * blockDim.x + threadIdx.x;

    kinetic_operator[idx] =
        exp(-0.5 * step * mass_inv * p[idx] * p[idx]) * n_inv;
}

// scalars[1] should contain <psi|Hpsi>
extern "C" __global__ void subtract_chemical_potential(
    const double2* psi,
    double2* h_psi,
    const double* unweighted_norm,
    const double* scalars
) {
    unsigned int idx = blockIdx.x * blockDim.x + threadIdx.x;

    double mu = scalars[1] / (unweighted_norm[0] * unweighted_norm[0]);
    h_psi[idx].x -= mu * psi[idx].x;
    h_psi[idx].y -= mu * psi[idx].y;
}

extern "C" __global__ void relative_residual(
    const double* unweighted_norm,
    double* scalars
) {
    if (!isfinite(unweighted_norm[0]) || unweighted_norm[0] <= 0.0 ||
        !isfinite(scalars[0]) || !isfinite(scalars[1]) ||
        !isfinite(scalars[2])) {
        scalars[3] = nan("");
    } else {
        scalars[3] = scalars[0] == 0.0 ? 0.0 : scalars[2] / scalars[0];
    }
}
