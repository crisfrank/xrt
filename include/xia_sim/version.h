#ifndef XIA_SIM_VERSION_H
#define XIA_SIM_VERSION_H

#include <stdint.h>

#define XIA_SIM_VERSION_MAJOR 0
#define XIA_SIM_VERSION_MINOR 2
#define XIA_SIM_VERSION_PATCH 0

/*
 * Compiler/runtime integration ABI. Increment the major field for an
 * incompatible kernel image or launch ABI change.
 */
#define XIA_SIM_ABI_VERSION_MAJOR 1
#define XIA_SIM_ABI_VERSION_MINOR 1
#define XIA_SIM_ABI_VERSION                                                    \
  ((uint32_t)((XIA_SIM_ABI_VERSION_MAJOR << 16) | XIA_SIM_ABI_VERSION_MINOR))

#endif
