extern "C" __global__ void normalize_component(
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

// residual_quantities[1] = <psi|Hpsi>
extern "C" __global__ void subtract_chemical_potential(
    const double2* psi,
    double2* h_psi,
    double unweighted_norm_sqr,
    const double* residual_quantities
) {
    unsigned int idx = blockIdx.x * blockDim.x + threadIdx.x;

    double mu = residual_quantities[1] / unweighted_norm_sqr;

    h_psi[idx].x -= mu * psi[idx].x;
    h_psi[idx].y -= mu * psi[idx].y;
}

// residual_quantities[0] = ||Hpsi||
// residual_quantities[2] = ||Hpsi - mu psi||
extern "C" __global__ void relative_residual(
    double* residual_quantities
) {
    if (!isfinite(residual_quantities[0]) || !isfinite(residual_quantities[1]) ||
        !isfinite(residual_quantities[2])) {
        residual_quantities[3] = nan("");
    } else {
        residual_quantities[3] = residual_quantities[0] == 0.0
            ? 0.0 : residual_quantities[2] / residual_quantities[0];
    }
}
