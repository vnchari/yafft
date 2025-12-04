//
// Created by Vivek Chari on 1/12/24.
//

#include "fft.h"
#include "common/number_theoretic.h"
#include "core/fft_pow2.h"
#include "prime/fft_rader.h"

fft_plan *generate_complex_plan(uint32_t N) {
  if (miller_rabin_primality_test((uint64_t) N)) {
    auto *plan = new rader_plan;
    populate_complex_rader_plan(N, plan);
    return plan;
  }
  assert((N & (N - 1)) == 0);
  auto *plan = new complex_plan;
  populate_complex_pow2_plan(N, plan);
  return plan;
}

real_plan *generate_real_plan(uint32_t N) {
  assert((N & (N - 1)) == 0);
  auto *plan = new real_plan;
  populate_real_pow2_plan(N, plan);
  return plan;
}

void fft_fwd_complex(const fft_plan *p, const packed_complex_ps &input,
                     packed_complex_ps &output) {
  if (p->kind() == COMPLEX_POW2)
    fwd_complex_fft_pow2_wrapper_ps((complex_plan *)p, input, output);
  if (p->kind() == RADER)
    fwd_complex_fft_rader_wrapper_ps((rader_plan *)p, input, output);
}

void fft_inv_complex(const fft_plan *p, const packed_complex_ps &input,
                     packed_complex_ps &output) {
  if (p->kind() == COMPLEX_POW2)
    inv_complex_fft_pow2_wrapper_ps((complex_plan *)p, input, output);
  if (p->kind() == RADER)
    inv_complex_fft_rader_wrapper_ps((rader_plan *)p, input, output);
}


void fft_fwd_real(const real_plan *p, const packed_real_ps &input,
                  packed_complex_ps &output) {
  fwd_real_fft_pow2_wrapper_ps(p, input, output);
}

void fft_inv_real(const real_plan *p, const packed_complex_ps &input,
                  packed_real_ps &output) {
  inv_real_fft_pow2_wrapper_ps(p, input, output);
}
