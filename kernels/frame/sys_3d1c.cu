extern "C" __global__ void apply_rotating_step_x(
    double2* psi,
    const double* op_xy,
    const double* op_xz,
    unsigned int size_y_pow,
    unsigned int size_z_pow
) {
    unsigned int idx = blockIdx.x * blockDim.x + threadIdx.x;
    uint2 pos = rotating_indices_x(idx, size_y_pow, size_z_pow);

    double factor = op_xy[pos.x] * op_xz[pos.y];
    psi[idx].x *= factor;
    psi[idx].y *= factor;
}

extern "C" __global__ void apply_rotating_step_y(
    double2* psi,
    const double* op_xy,
    const double* op_zy,
    unsigned int size_y_pow,
    unsigned int size_z_pow
) {
    unsigned int idx = blockIdx.x * blockDim.x + threadIdx.x;
    uint2 pos = rotating_indices_y(idx, size_y_pow, size_z_pow);

    double factor = op_xy[pos.x] * op_zy[pos.y];
    psi[idx].x *= factor;
    psi[idx].y *= factor;
}

extern "C" __global__ void apply_rotating_step_z(
    double2* psi,
    const double* op_xz,
    const double* op_yz,
    unsigned int size_y_pow,
    unsigned int size_z_pow
) {
    unsigned int idx = blockIdx.x * blockDim.x + threadIdx.x;
    uint2 pos = rotating_indices_z(idx, size_y_pow, size_z_pow);

    double factor = op_xz[pos.x] * op_yz[pos.y];
    psi[idx].x *= factor;
    psi[idx].y *= factor;
}

extern "C" __global__ void apply_rotating_step_x_complex(
    double2* psi,
    const double2* op_xy,
    const double2* op_xz,
    unsigned int size_y_pow,
    unsigned int size_z_pow
) {
    unsigned int idx = blockIdx.x * blockDim.x + threadIdx.x;
    uint2 pos = rotating_indices_x(idx, size_y_pow, size_z_pow);

    double2 factor = apply_rotating_factor(op_xy[pos.x], op_xz[pos.y]);
    psi[idx] = apply_rotating_factor(psi[idx], factor);
}

extern "C" __global__ void apply_rotating_step_y_complex(
    double2* psi,
    const double2* op_xy,
    const double2* op_zy,
    unsigned int size_y_pow,
    unsigned int size_z_pow
) {
    unsigned int idx = blockIdx.x * blockDim.x + threadIdx.x;
    uint2 pos = rotating_indices_y(idx, size_y_pow, size_z_pow);

    double2 factor = apply_rotating_factor(op_xy[pos.x], op_zy[pos.y]);
    psi[idx] = apply_rotating_factor(psi[idx], factor);
}

extern "C" __global__ void apply_rotating_step_z_complex(
    double2* psi,
    const double2* op_xz,
    const double2* op_yz,
    unsigned int size_y_pow,
    unsigned int size_z_pow
) {
    unsigned int idx = blockIdx.x * blockDim.x + threadIdx.x;
    uint2 pos = rotating_indices_z(idx, size_y_pow, size_z_pow);

    double2 factor = apply_rotating_factor(op_xz[pos.x], op_yz[pos.y]);
    psi[idx] = apply_rotating_factor(psi[idx], factor);
}
