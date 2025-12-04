//
// Created by Vivek Chari on 1/2/24.
//

#ifndef FFT_FFT_RADER_H
#define FFT_FFT_RADER_H

#include <cstdint>
#include <thread>
#include <unordered_map>
#include <vector>

#include "common/types.h"
#include "common/number_theoretic.h"
#include "core/fft_pow2.h"

void populate_complex_rader_plan(uint32_t N, rader_plan *plan);

void fft_rader_ps(const rader_plan *plan, uint32_t in_stride,
                  uint32_t out_stride, const float *RESTRICTED_POINTER ire,
                  const float *RESTRICTED_POINTER iim,
                  float *RESTRICTED_POINTER ore, float *RESTRICTED_POINTER oim);

void fwd_complex_fft_rader_wrapper_ps(const rader_plan *plan,
                                      const packed_complex_ps &inp,
                                      packed_complex_ps &out);

void inv_complex_fft_rader_wrapper_ps(const rader_plan *plan,
                                      const packed_complex_ps &inp,
                                      packed_complex_ps &out);

#endif  // FFT_FFT_RADER_H
