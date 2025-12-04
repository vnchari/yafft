//
// Created by Vivek Chari on 1/12/24.
//

#ifndef FFT_FFT_H
#define FFT_FFT_H

#include "common/types.h"

fft_plan* generate_complex_plan(uint32_t N);

real_plan* generate_real_plan(uint32_t N);

void fft_fwd_real(const real_plan *p, const packed_real_ps &input,
                  packed_complex_ps &output);

void fft_inv_real(const real_plan *p, const packed_complex_ps &input,
                  packed_real_ps &output);

void fft_fwd_complex(const fft_plan* p, const packed_complex_ps& input,
                     packed_complex_ps& output);

void fft_inv_complex(const fft_plan* p, const packed_complex_ps& input,
                     packed_complex_ps& output);

#endif  // FFT_FFT_H
