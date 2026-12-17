extern "C" __global__ void apply_rotating_step_x(
    double2* psi1,
    double2* psi2,
    const double* op1_xy,
    const double* op1_xz,
    const double* op2_xy,
    const double* op2_xz,
    unsigned int size_y_pow,
    unsigned int size_z_pow
) {
    unsigned int idx = blockIdx.x * blockDim.x + threadIdx.x;
    uint2 pos = rotating_indices_x(idx, size_y_pow, size_z_pow);

    double factor1 = op1_xy[pos.x] * op1_xz[pos.y];
    psi1[idx].x *= factor1;
    psi1[idx].y *= factor1;
    double factor2 = op2_xy[pos.x] * op2_xz[pos.y];
    psi2[idx].x *= factor2;
    psi2[idx].y *= factor2;
}

extern "C" __global__ void apply_rotating_step_y(
    double2* psi1,
    double2* psi2,
    const double* op1_xy,
    const double* op1_zy,
    const double* op2_xy,
    const double* op2_zy,
    unsigned int size_y_pow,
    unsigned int size_z_pow
) {
    unsigned int idx = blockIdx.x * blockDim.x + threadIdx.x;
    uint2 pos = rotating_indices_y(idx, size_y_pow, size_z_pow);

    double factor1 = op1_xy[pos.x] * op1_zy[pos.y];
    psi1[idx].x *= factor1;
    psi1[idx].y *= factor1;
    double factor2 = op2_xy[pos.x] * op2_zy[pos.y];
    psi2[idx].x *= factor2;
    psi2[idx].y *= factor2;
}

extern "C" __global__ void apply_rotating_step_z(
    double2* psi1,
    double2* psi2,
    const double* op1_xz,
    const double* op1_yz,
    const double* op2_xz,
    const double* op2_yz,
    unsigned int size_y_pow,
    unsigned int size_z_pow
) {
    unsigned int idx = blockIdx.x * blockDim.x + threadIdx.x;
    uint2 pos = rotating_indices_z(idx, size_y_pow, size_z_pow);

    double factor1 = op1_xz[pos.x] * op1_yz[pos.y];
    psi1[idx].x *= factor1;
    psi1[idx].y *= factor1;
    double factor2 = op2_xz[pos.x] * op2_yz[pos.y];
    psi2[idx].x *= factor2;
    psi2[idx].y *= factor2;
}

extern "C" __global__ void apply_rotating_step_x_complex(
    double2* psi1,
    double2* psi2,
    const double2* op1_xy,
    const double2* op1_xz,
    const double2* op2_xy,
    const double2* op2_xz,
    unsigned int size_y_pow,
    unsigned int size_z_pow
) {
    unsigned int idx = blockIdx.x * blockDim.x + threadIdx.x;
    uint2 pos = rotating_indices_x(idx, size_y_pow, size_z_pow);

    double2 factor1 = apply_rotating_factor(op1_xy[pos.x], op1_xz[pos.y]);
    psi1[idx] = apply_rotating_factor(psi1[idx], factor1);
    double2 factor2 = apply_rotating_factor(op2_xy[pos.x], op2_xz[pos.y]);
    psi2[idx] = apply_rotating_factor(psi2[idx], factor2);
}

extern "C" __global__ void apply_rotating_step_y_complex(
    double2* psi1,
    double2* psi2,
    const double2* op1_xy,
    const double2* op1_zy,
    const double2* op2_xy,
    const double2* op2_zy,
    unsigned int size_y_pow,
    unsigned int size_z_pow
) {
    unsigned int idx = blockIdx.x * blockDim.x + threadIdx.x;
    uint2 pos = rotating_indices_y(idx, size_y_pow, size_z_pow);

    double2 factor1 = apply_rotating_factor(op1_xy[pos.x], op1_zy[pos.y]);
    psi1[idx] = apply_rotating_factor(psi1[idx], factor1);
    double2 factor2 = apply_rotating_factor(op2_xy[pos.x], op2_zy[pos.y]);
    psi2[idx] = apply_rotating_factor(psi2[idx], factor2);
}

extern "C" __global__ void apply_rotating_step_z_complex(
    double2* psi1,
    double2* psi2,
    const double2* op1_xz,
    const double2* op1_yz,
    const double2* op2_xz,
    const double2* op2_yz,
    unsigned int size_y_pow,
    unsigned int size_z_pow
) {
    unsigned int idx = blockIdx.x * blockDim.x + threadIdx.x;
    uint2 pos = rotating_indices_z(idx, size_y_pow, size_z_pow);

    double2 factor1 = apply_rotating_factor(op1_xz[pos.x], op1_yz[pos.y]);
    psi1[idx] = apply_rotating_factor(psi1[idx], factor1);
    double2 factor2 = apply_rotating_factor(op2_xz[pos.x], op2_yz[pos.y]);
    psi2[idx] = apply_rotating_factor(psi2[idx], factor2);
}
