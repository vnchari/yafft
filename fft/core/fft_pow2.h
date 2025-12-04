//
// Created by Vivek Chari on 1/2/24.
//

#ifndef FFT_FFT_POW2_H
#define FFT_FFT_POW2_H

#include <cstdio>
#include "common/types.h"
#include "thread_pool.h"

#include "vector_kernels.h"

uint32_t *tensor_index_permutation(uint32_t num_dims,
                                   const uint32_t *tensor_dims,
                                   const uint32_t *permutation,
                                   uint32_t scaling_factor = 1);
void internal_complex_pow2_plan_gen(uint32_t N, fft_plan *plan,
                                    uint32_t num_iter);

void populate_complex_pow2_plan(uint32_t N, complex_plan *plan);

void populate_real_pow2_plan(uint32_t N, real_plan *plan);

void fwd_fft_pow2_ps(uint32_t stage, const complex_plan *plan,
                     const float *RESTRICTED_POINTER ire,
                     const float *RESTRICTED_POINTER iim,
                     float *RESTRICTED_POINTER ore,
                     float *RESTRICTED_POINTER oim);

void fwd_complex_fft_pow2_wrapper_ps(const complex_plan *plan,
                                     const packed_complex_ps &inp,
                                     packed_complex_ps &out);

void fwd_real_fft_pow2_wrapper_ps(const real_plan *plan,
                                  const packed_real_ps &inp,
                                  packed_complex_ps &out);


void inv_real_fft_pow2_wrapper_ps(const real_plan *plan,
                                  const packed_complex_ps &inp,
                                  packed_real_ps &out);

void inv_complex_fft_pow2_wrapper_ps(const complex_plan *plan,
                                     const packed_complex_ps &inp,
                                     packed_complex_ps &out);


#endif  // FFT_FFT_POW2_H
