#ifndef XIA_SIM_RUNTIME_H
#define XIA_SIM_RUNTIME_H

#include <stdint.h>

#include "xia_sim/version.h"

#ifdef __cplusplus
extern "C" {
#endif

/*
 * Introspection is deliberately part of the public API. It prevents a
 * bring-up run from being mistaken for execution of a finished XIA ISA image.
 */
uint32_t xiaSimGetAbiVersion(void);
const char *xiaSimGetExecutionEngine(void);
const char *xiaSimGetVersionString(void);

/*
 * HostRef device-printf boundary. xiasimcc rewrites printf calls made from
 * __global__ and __device__ function bodies to this entry point. Calls are
 * valid only while a simulated work-item is executing; output is buffered by
 * the runtime and flushed in deterministic work-item order at synchronization.
 */
int xiaSimDevicePrintf(const char *format, ...);

#ifdef __cplusplus
}
#endif

#endif
