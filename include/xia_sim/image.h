#ifndef XIA_SIM_IMAGE_H
#define XIA_SIM_IMAGE_H

#include <stddef.h>
#include <stdint.h>

/*
 * XIA image v1 wire format.
 *
 * Every integer is encoded little-endian. The header is exactly 64 bytes and
 * is followed immediately by the payload. Keeping the container independent
 * of the target endianness lets a host runtime validate it before a future XIA
 * executor interprets the payload.
 */
#define XIA_SIM_IMAGE_V1_MAGIC_SIZE 8U
#define XIA_SIM_IMAGE_V1_HEADER_SIZE 64U
#define XIA_SIM_IMAGE_V1_VERSION_MAJOR 1U
#define XIA_SIM_IMAGE_V1_VERSION_MINOR 0U
#define XIA_SIM_IMAGE_V1_FLAGS_NONE 0U

/*
 * __cudaRegisterFatBinary does not carry a blob length. A conservative bound,
 * together with the duplicated complemented length in the header, prevents a
 * malformed header from causing an unbounded payload scan.
 */
#define XIA_SIM_IMAGE_V1_MAX_SIZE (256ULL * 1024ULL * 1024ULL)

#if defined(_MSC_VER)
#pragma pack(push, 1)
#define XIA_SIM_IMAGE_PACKED
#elif defined(__clang__) || defined(__GNUC__)
#define XIA_SIM_IMAGE_PACKED __attribute__((__packed__))
#else
#define XIA_SIM_IMAGE_PACKED
#endif

typedef struct XIA_SIM_IMAGE_PACKED xia_sim_image_header_v1 {
  uint8_t magic[XIA_SIM_IMAGE_V1_MAGIC_SIZE];
  uint16_t version_major_le;
  uint16_t version_minor_le;
  uint32_t header_size_le;
  uint64_t image_size_le;
  uint64_t image_size_complement_le;
  uint64_t payload_offset_le;
  uint64_t payload_size_le;
  uint64_t payload_hash_le;
  uint32_t flags_le;
  uint32_t reserved_le;
} xia_sim_image_header_v1;

#if defined(_MSC_VER)
#pragma pack(pop)
#endif
#undef XIA_SIM_IMAGE_PACKED

#if defined(__cplusplus)
static_assert(sizeof(xia_sim_image_header_v1) == XIA_SIM_IMAGE_V1_HEADER_SIZE,
              "XIA image v1 header must remain exactly 64 bytes");
#elif defined(__STDC_VERSION__) && __STDC_VERSION__ >= 201112L
_Static_assert(sizeof(xia_sim_image_header_v1) ==
                   XIA_SIM_IMAGE_V1_HEADER_SIZE,
               "XIA image v1 header must remain exactly 64 bytes");
#endif

typedef enum xia_sim_image_status {
  XIA_SIM_IMAGE_VALID = 0,
  XIA_SIM_IMAGE_NULL = 1,
  XIA_SIM_IMAGE_TRUNCATED = 2,
  XIA_SIM_IMAGE_BAD_MAGIC = 3,
  XIA_SIM_IMAGE_UNSUPPORTED_VERSION = 4,
  XIA_SIM_IMAGE_MALFORMED_HEADER = 5,
  XIA_SIM_IMAGE_TOO_LARGE = 6,
  XIA_SIM_IMAGE_SIZE_MISMATCH = 7,
  XIA_SIM_IMAGE_HASH_MISMATCH = 8
} xia_sim_image_status;

typedef struct xia_sim_image_view_v1 {
  const uint8_t *image;
  size_t image_size;
  const uint8_t *payload;
  size_t payload_size;
  uint32_t flags;
} xia_sim_image_view_v1;

#ifdef __cplusplus
extern "C" {
#endif

/*
 * Return the FNV-1a 64-bit hash used by XIA image v1 payloads.
 */
uint64_t xiaSimImagePayloadHashV1(const void *payload, size_t payload_size);

/*
 * Validate one complete image. available_size must be the exact number of
 * accessible bytes in image; trailing or truncated data is rejected.
 */
xia_sim_image_status
xiaSimValidateImageV1(const void *image, size_t available_size,
                      xia_sim_image_view_v1 *view);

const char *xiaSimImageStatusString(xia_sim_image_status status);

#ifdef __cplusplus
}
#endif

#endif
