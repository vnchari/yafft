//
// Created by Vivek Chari on 1/2/24.
//

#include "fft_rader.h"

static inline uint32_t nearestpow2(uint32_t v) {
  v--;
  v |= v >> 1;
  v |= v >> 2;
  v |= v >> 4;
  v |= v >> 8;
  v |= v >> 16;
  v++;
  return v;
}

void fft_rader_ps(const rader_plan *plan, uint32_t in_stride,
                  uint32_t out_stride, const float *ire,
                  const float *RESTRICTED_POINTER iim,
                  float *RESTRICTED_POINTER ore,
                  float *RESTRICTED_POINTER oim) {
  uint32_t totient = plan->N - 1;
  const uint32_t *perm = plan->input_permutation;
  const uint32_t *invperm = perm + totient;
  const packed_complex_ps *rudft = plan->transformed_roots_of_unity;
  uint32_t padded_len = rudft->N;
  uint32_t pad_offset = padded_len - totient;
  auto *t1 = plan->scratch;
  auto *t2 = ((float *)plan->scratch + padded_len);
  packed_complex_ps operating_inp(padded_len, t1, t2);
  auto *opire = operating_inp.re;
  auto *opiim = operating_inp.im;
  opire[0] = ire[perm[0] * in_stride];
  opiim[0] = iim[perm[0] * in_stride];
  float dc_offset_re = ire[0 * in_stride] + opire[0];
  float dc_offset_im = iim[0 * in_stride] + opiim[0];
  for (uint32_t i = 1; i < padded_len; i++) {
    if (i <= pad_offset) {
      opire[i] = 0;
      opiim[i] = 0;
    } else {
      opire[i] = ire[perm[i - pad_offset] * in_stride];
      opiim[i] = iim[perm[i - pad_offset] * in_stride];
      dc_offset_re += opire[i];
      dc_offset_im += opiim[i];
    }
  }
  auto *t3 = ((float *)plan->scratch + 2 * padded_len);
  auto *t4 = ((float *)plan->scratch + 3 * padded_len);
  packed_complex_ps tmp(padded_len, t3, t4);
  fwd_complex_fft_pow2_wrapper_ps((complex_plan *)plan, operating_inp, tmp);
  for (uint32_t i = 0; i < padded_len; i += 8) {
    //(ac - bd) + (ad + bc)i
    __m256 a = _mm256_load_ps(tmp.re + i);
    __m256 b = _mm256_load_ps(tmp.im + i);
    __m256 c = _mm256_load_ps(rudft->re + i);
    __m256 d = _mm256_load_ps(rudft->im + i);
    _mm256_store_ps(tmp.re + i, vec<__m256>::complex_multiply_real(a, b, c, d));
    _mm256_store_ps(tmp.im + i, vec<__m256>::complex_multiply_imag(a, b, c, d));
  }
  inv_complex_fft_pow2_wrapper_ps((complex_plan *)plan, tmp, operating_inp);
  ore[0 * out_stride] = dc_offset_re;
  oim[0 * out_stride] = dc_offset_im;
  for (uint32_t i = 0; i < totient; i++) {
    ore[out_stride * invperm[i]] = opire[i] + ire[0 * in_stride];
    oim[out_stride * invperm[i]] = opiim[i] + iim[0 * in_stride];
  }
}
void fwd_complex_fft_rader_wrapper_ps(const rader_plan *plan,
                                      const packed_complex_ps &inp,
                                      packed_complex_ps &out) {
  fft_rader_ps(plan, 1, 1, inp.re, inp.im, out.re, out.im);
}

void inv_complex_fft_rader_wrapper_ps(const rader_plan *plan,
                                      const packed_complex_ps &inp,
                                      packed_complex_ps &out) {
  inp.conjugate();
  fft_rader_ps(plan, 1, 1, inp.re, inp.im, out.re, out.im);
  out.conjugate();
  out.scale(1.0f / (float)plan->N);
}

void populate_complex_rader_plan(uint32_t N, rader_plan *plan) {
  uint32_t totient = N - 1;
  uint32_t padded_len =
      !((totient & (totient - 1))) ? N - 1 : nearestpow2(2 * N - 3);
  auto *scratch = new (std::align_val_t(FFT_ALIGNMENT)) float[padded_len * 4];
  auto *perm = new (std::align_val_t(FFT_ALIGNMENT)) uint32_t[totient * 2];
  uint32_t prt = gen_primitive_root(N);
  uint32_t inv = prime_mod_multi_inverse(prt, N);
  auto *t1 = scratch;
  auto *t2 = ((float *)scratch + padded_len);
  packed_complex_ps operating_ru(padded_len, t1, t2);
  auto *oprure = operating_ru.re;
  auto *opruim = operating_ru.im;
  uint32_t inv_perm = 1;
  uint32_t forward_perm = 1;
  perm[0] = forward_perm;
  perm[0 + totient] = inv_perm;
  oprure[0] = cosf((-2 * PI_FLOAT * (float)(inv_perm)) / (float)N);
  opruim[0] = sinf((-2 * PI_FLOAT * (float)(inv_perm)) / (float)N);
  for (uint32_t i = 1; i < padded_len; i++) {
    if (i >= totient) {
      oprure[i] = oprure[i % totient];
      opruim[i] = opruim[i % totient];
      continue;
    }
    inv_perm = mulmod(inv, inv_perm, N);
    forward_perm = mulmod(prt, forward_perm, N);
    perm[i] = forward_perm;
    perm[totient + i] = inv_perm;
    oprure[i] = cosf((-2 * PI_FLOAT * (float)(inv_perm)) / (float)N);
    opruim[i] = sinf((-2 * PI_FLOAT * (float)(inv_perm)) / (float)N);
  }
  auto *rufftout = new packed_complex_ps(padded_len);
  populate_complex_pow2_plan(padded_len, (complex_plan *)plan);
  plan->transformed_roots_of_unity = rufftout;
  plan->scratch = scratch;
  plan->input_permutation = perm;
  plan->N = N;
  fwd_complex_fft_pow2_wrapper_ps((complex_plan *)plan, operating_ru,
                                  *rufftout);
}
