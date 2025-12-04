//
// Created by Vivek Chari on 1/1/24.
//

#ifndef FFT_KERNELS_H
#define FFT_KERNELS_H

#include <cstdint>

#include "common/types.h"

#define PI_FLOAT \
  3.1415926535897932384626433832795028841971693993751058209749445923f
#define ONEOVER_SQRT2_FLOAT \
  0.7071067811865475244008443621048490392848359376884740365883398689f
#define complex_multiply_re(a, b, c, d) ((a * c) - (b * d))
#define complex_multiply_im(a, b, c, d) ((a * d) + (b * c))

void oop_rad2_ps(uint32_t in_stride, const float *RESTRICTED_POINTER ire,
                 const float *RESTRICTED_POINTER iim,
                 float *RESTRICTED_POINTER ore, float *RESTRICTED_POINTER oim);

void ip_rad2_ps(uint32_t stride, float *RESTRICTED_POINTER ire,
                float *RESTRICTED_POINTER iim);

void fwd_oop_rad4_ps(uint32_t in_stride, const float *RESTRICTED_POINTER ire,
                     const float *RESTRICTED_POINTER iim,
                     float *RESTRICTED_POINTER ore,
                     float *RESTRICTED_POINTER oim);

void fwd_ip_rad4_ps(uint32_t stride, float *RESTRICTED_POINTER ire,
                    float *RESTRICTED_POINTER iim);

void fwd_oop_rad8_ps(uint32_t in_stride, const float *RESTRICTED_POINTER ire,
                     const float *RESTRICTED_POINTER iim,
                     float *RESTRICTED_POINTER ore,
                     float *RESTRICTED_POINTER oim);

void fwd_scale_ip_rad8_ps(uint32_t stride, const float *RESTRICTED_POINTER tre,
                          const float *RESTRICTED_POINTER tim,
                          float *RESTRICTED_POINTER ire,
                          float *RESTRICTED_POINTER iim);

void fwd_ip_rad8_ps(uint32_t stride, float *RESTRICTED_POINTER ire,
                    float *RESTRICTED_POINTER iim);


void fwd_scale_ip_rad4_ps(uint32_t stride, const float *RESTRICTED_POINTER tre,
                          const float *RESTRICTED_POINTER tim,
                          float *RESTRICTED_POINTER ire,
                          float *RESTRICTED_POINTER iim);

void fwd_oop_rad8_ps_new(uint32_t in_stride, const float *RESTRICTED_POINTER ire,
                         const float *RESTRICTED_POINTER iim,
                         float *RESTRICTED_POINTER ore,
                         float *RESTRICTED_POINTER oim);

#endif  // FFT_KERNELS_H
