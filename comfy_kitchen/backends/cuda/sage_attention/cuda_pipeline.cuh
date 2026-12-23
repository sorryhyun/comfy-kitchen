/*
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

// The Windows SDK (sal.h) defines `__out` as an empty macro, and CCCL's generated
// tcgen05_ld.h names a parameter `__out` until CUDA 13.4. In CUDA 13.2 and 13.3 that code
// is on for sm_100f too, where `__out[0]` then reads as `[0]`.
#pragma push_macro("__out")
#undef __out
#include <cuda/pipeline>
#pragma pop_macro("__out")
