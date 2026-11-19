# Third-party notices

## GNU C Library (glibc) 2.39 adaptation

The `gamma(double q)` CUDA helper in `src/cuda_particles.cu` adapts the non-FMA
compensated `e_hypot.c` implementation from glibc 2.39 for arguments `(1,q)`.

Copyright (C) 2021-2024 Free Software Foundation, Inc.
SPDX-License-Identifier: LGPL-2.1-or-later

Upstream source:
https://github.com/bminor/glibc/blob/release/2.39/master/sysdeps/ieee754/dbl-64/e_hypot.c

The complete GNU Lesser General Public License version 2.1 is included at
[third_party/glibc/COPYING.LIB](third_party/glibc/COPYING.LIB).
[Provenance and modifications](third_party/glibc/PROVENANCE.md) identify the
adaptation and numerical scope. Retain the source attribution, license and
applicable notices when copying or distributing this helper. It is provided
without warranty under the included upstream terms.

This notice does not apply a project-wide license to unrelated code. The
included license describes the relevant source/notice and combined-work terms;
this document does not establish compliance of a particular binary distribution.

## Build and analysis dependencies

CUDA/CUB, WarpX, AMReX, openPMD-api, NumPy, h5py and the optional plotting/document
libraries retain their respective upstream terms. Dependency environments and
third-party simulation sources are not vendored here. The analysis lock records
one plotting environment; the data-reader pins describe another environment.

## Report and presentation

The report/deck were produced with ReportLab, python-pptx, pypdf, Pillow and
PyMuPDF; those libraries are not bundled. Scientific schematics are authored
from the implementation's semantics. The presentation and report retain their
research references. No new license grant is inferred from public visibility.
