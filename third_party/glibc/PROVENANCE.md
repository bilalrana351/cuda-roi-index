# glibc-derived compensated hypot specialization

Upstream project: GNU C Library (glibc), version 2.39, non-FMA double-precision
`sysdeps/ieee754/dbl-64/e_hypot.c`.

Upstream reference:
https://github.com/bminor/glibc/blob/release/2.39/master/sysdeps/ieee754/dbl-64/e_hypot.c

This release-branch URL is not an immutable source-content hash. The existing
adaptation and its notice were retained; public packaging did not re-fetch or
claim a new verification of an upstream revision.

Copyright (C) 2021-2024 Free Software Foundation, Inc.
SPDX-License-Identifier: LGPL-2.1-or-later

The device `gamma(double q)` helper in `src/cuda_particles.cu` specializes the
compensated non-FMA algorithm to `hypot(1,q)` for nonnegative q. It selects
`a=max(1,q)` and `b=min(1,q)`, preserves compensated operation order, uses a
wide-ratio branch to avoid unsafe squaring, and uses CUDA round-to-nearest
intrinsics at sensitive operations. It does not vendor the full generic hypot
entry point, special-value dispatch or scaling machinery. Surrounding particle
code is not represented as copied glibc code.

The full license is [COPYING.LIB](COPYING.LIB). Its bytes and the adapted
helper's source notice are preserved. Strict host/device threshold agreement
was validated on the recorded GNU/glibc/CUDA environment and must be retested
before changing arithmetic, fast-math modes, toolchains or supported platforms.
See [architecture](../../docs/public/architecture.md) and
[third-party notices](../../THIRD_PARTY_NOTICES.md).

This notice does not assign a project-wide license or establish that a
particular combined source/binary distribution satisfies all license obligations.
