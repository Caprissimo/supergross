# supergross-macros

This crate provides the procedural macro behind
[`supergross::closure!`](https://docs.rs/supergross/latest/supergross/macro.closure.html),
which lets you use the same closure on the CPU and on CUDA GPUs.

Add [SuperGross](https://crates.io/crates/supergross) to your project and
import the macro with `use supergross::closure;`. You don't need to depend
on `supergross-macros` directly.
