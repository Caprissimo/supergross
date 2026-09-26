pub struct OneComponent<P, VExt, VInt> {
    pub(crate) psi: P,
    pub(crate) v_ext: VExt,
    pub(crate) v_int: VInt,
}

impl<P, VExt, VInt> OneComponent<P, VExt, VInt> {
    pub(crate) fn new(psi: P, v_ext: VExt, v_int: VInt) -> Self {
        Self { psi, v_ext, v_int }
    }
}
