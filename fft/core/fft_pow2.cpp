//
// Created by Vivek Chari on 1/2/24.
//

#include "fft_pow2.h"

uint32_t *tensor_index_permutation(uint32_t num_dims,
                                   const uint32_t *tensor_dims,
                                   const uint32_t *permutation,
                                   uint32_t scaling_factor) {
  uint32_t place_values[16];
  uint32_t value = 1;
  for (int i = (int)num_dims - 1; i >= 0; i--) {
    place_values[i] = value;
    value *= tensor_dims[i];
  }
  uint32_t *out = new (std::align_val_t(FFT_ALIGNMENT)) uint32_t[value];
  for (uint32_t i = 0; i < value; i++) {
    uint32_t val = 0;
    val += (i % tensor_dims[permutation[num_dims - 1]]) *
           place_values[permutation[num_dims - 1]];
    uint32_t tmp = i / tensor_dims[permutation[num_dims - 1]];
    for (int j = (int)num_dims - 2; j >= 0; j--) {
      val += (tmp % tensor_dims[permutation[j]]) * place_values[permutation[j]];
      tmp /= tensor_dims[permutation[j]];
    }
    out[i] = val * scaling_factor;
  }
  return out;
}

void internal_complex_pow2_plan_gen(uint32_t N, fft_plan *plan,
                                    uint32_t num_iter) {
  plan->n_stages = 0;
  plan->iterations[0] = num_iter;
  uint32_t radix = 1;
  while (N != 1) {
    int pow2 = 31 - __builtin_clz(N);
    radix = (pow2 % 3 == 0) ? 8 : 4;
    plan->radices[plan->n_stages] = radix;
    plan->iterations[plan->n_stages + 1] =
        plan->iterations[plan->n_stages] * radix;
    plan->sizes[plan->n_stages] = N;
    plan->n_stages++;
    N /= radix;
  }
  uint32_t permutation[16];
  uint32_t dimensions[16];
  permutation[0] = 0;
  dimensions[0] = num_iter;
  for (uint32_t i = 0; i < plan->n_stages - 1; i++) {
    permutation[i + 1] = plan->n_stages - 1 - i;
    dimensions[i + 1] = plan->radices[i];
  }
  plan->tensor_permutation =
      tensor_index_permutation(plan->n_stages, dimensions, permutation, radix);
  plan->stride = (plan->sizes[0] / plan->radices[0]);
  for (size_t k = 0; k < plan->n_stages; k++) {
    uint32_t tmpN = plan->sizes[k];
    uint32_t rad = plan->radices[k];
    uint32_t other_factor = tmpN / rad;
    auto ru_arr = new (std::align_val_t(FFT_ALIGNMENT)) float[tmpN * 2];
    for (size_t i = 0, linear_index = 0; i < rad; i++) {
      for (size_t j = 0; j < other_factor; j++, linear_index++) {
        float val = (-2.f * PI_FLOAT * (float)(i * j)) / (float)tmpN;
        ru_arr[linear_index] = cosf(val);
        ru_arr[linear_index + tmpN] = sinf(val);
      }
    }
    plan->roots_of_unity[k] = ru_arr;
  }
}

void populate_complex_pow2_plan(uint32_t N, complex_plan *plan) {
  internal_complex_pow2_plan_gen(N, plan, 1);
}

void populate_real_pow2_plan(uint32_t N, real_plan *plan) {
  if (N <= 8) {
    fprintf(stderr, "real fft size must be greater than 8");
    abort();
  }
  auto twiddle = new (std::align_val_t(FFT_ALIGNMENT)) float[N];
  for (size_t i = 0; i < (N / 2); i++) {
    twiddle[i] = cosf(-2.0f * PI_FLOAT * (float)i / ((float)N));
    twiddle[i + (N / 2)] = sinf(-2.0f * PI_FLOAT * (float)i / ((float)N));
  }
  internal_complex_pow2_plan_gen(N / 2, plan, 1);
  plan->scratch = new (std::align_val_t(FFT_ALIGNMENT)) float[N + 1];
  plan->post_process_roots_of_unity = twiddle;
}

//void fwd_fft_pow2_ps(uint32_t stage, const complex_plan *plan,
//                     const float *RESTRICTED_POINTER ire,
//                     const float *RESTRICTED_POINTER iim,
//                     float *RESTRICTED_POINTER ore,
//                     float *RESTRICTED_POINTER oim) {
//  uint32_t N = plan->sizes[stage];
//  if (N == 4) return vec_oop_fwd_rad4_ps(stage, plan, ire, iim, ore, oim);
//  if (N == 8) return vec_oop_fwd_rad8_ps(stage, plan, ire, iim, ore, oim);
//  fwd_fft_pow2_ps(stage + 1, plan, ire, iim, ore, oim);
//  uint32_t radix = plan->radices[stage];
//  uint32_t other_factor = N / radix;
//  uint32_t total_iterations = plan->iterations[stage];
//  const float *RESTRICTED_POINTER tre = plan->roots_of_unity[stage];
//  const float *RESTRICTED_POINTER tim = plan->roots_of_unity[stage] + N;
//  switch (radix) {
//    case 8:
//      for (size_t i = 0; i < total_iterations; i++)
//        vec_ip_fwd_rad8_ps(other_factor, tre, tim, ore + i * N, oim + i * N);
//      return;
//    case 4:
//      for (size_t i = 0; i < total_iterations; i++)
//        vec_ip_fwd_rad4_ps(other_factor, tre, tim, ore + i * N, oim + i * N);
//      return;
//    default:
//      __builtin_unreachable();
//  }
//}

void fwd_fft_pow2_ps(uint32_t stage, const complex_plan *plan,
                     const float *RESTRICTED_POINTER ire,
                     const float *RESTRICTED_POINTER iim,
                     float *RESTRICTED_POINTER ore,
                     float *RESTRICTED_POINTER oim) {
  while(plan->sizes[stage] != 4 && plan->sizes[stage] != 8)
    stage += 1;
  switch (plan->sizes[stage]) {
    case 8: vec_oop_fwd_rad8_ps(stage, plan, ire, iim, ore, oim); break;
    case 4: vec_oop_fwd_rad4_ps(stage, plan, ire, iim, ore, oim); break;
    default:
      __builtin_unreachable();
  }
  do {
      stage--;
      uint32_t N = plan->sizes[stage];
      uint32_t radix = plan->radices[stage];
      uint32_t other_factor = N / radix;
      uint32_t total_iterations = plan->iterations[stage];
      const float *RESTRICTED_POINTER tre = plan->roots_of_unity[stage];
      const float *RESTRICTED_POINTER tim = plan->roots_of_unity[stage] + N;
      switch (radix) {
        case 8:
          for (size_t i = 0; i < total_iterations; i++)
            vec_ip_fwd_rad8_ps(other_factor, tre, tim, ore + i * N, oim + i * N);
          continue;
        case 4:
          for (size_t i = 0; i < total_iterations; i++)
            vec_ip_fwd_rad4_ps(other_factor, tre, tim, ore + i * N, oim + i * N);
          continue;
        default:
          __builtin_unreachable();
      }
  } while(stage != 0);
}

void fwd_complex_fft_pow2_wrapper_ps(const complex_plan *pl,
                                     const packed_complex_ps &inp,
                                     packed_complex_ps &out) {
  fwd_fft_pow2_ps(0, pl, inp.re, inp.im, out.re, out.im);
}

void inv_complex_fft_pow2_wrapper_ps(const complex_plan *p,
                                     const packed_complex_ps &inp,
                                     packed_complex_ps &out) {
  fwd_fft_pow2_ps(0, p, inp.im, inp.re, out.im, out.re);
  out.scale(1.0f / (float)p->sizes[0]);
}
void fwd_real_fft_pow2_wrapper_ps(const real_plan *plan,
                                  const packed_real_ps &inp,
                                  packed_complex_ps &out) {
  uint32_t size = inp.N;
  if (inp.real_N != out.N) {
    fprintf(stderr, "out size must be %ul", inp.real_N);
    abort();
  }
  fwd_fft_pow2_ps(0, (complex_plan *)plan, inp.re, inp.im, plan->scratch,
                  plan->scratch + size);
  const auto *RESTRICTED_POINTER scratch = plan->scratch;
  const float *RESTRICTED_POINTER twiddle = plan->post_process_roots_of_unity;
  auto *RESTRICTED_POINTER ore = out.re;
  auto *RESTRICTED_POINTER oim = out.im;
#ifdef __AVX512F__
  if (size > 256) {
    typedef __m512 cur;
    const uint32_t stride = 16;

    for (uint32_t i = 0; i < size; i += stride) {
      auto tre = vec<cur>::load(twiddle + i);
      auto tim = vec<cur>::load(twiddle + size + i);

      auto re = vec<cur>::load(scratch + i);
      auto im = vec<cur>::load(scratch + size + i);
      auto reversed_re = vec<cur>::load_reverse(scratch + size - i - stride + 1);
      auto reversed_im = vec<cur>::load_reverse(scratch + size + size - i - stride + 1);
      auto tmpre = 0.5f * (im + reversed_im);
      auto tmpim = -0.5f * (re - reversed_re);
      auto t1 = vec<cur>::complex_multiply_real(tmpre, tmpim, tre, tim);
      auto ore_i = 0.5f * (re + reversed_re);
      auto oim_i = 0.5f * (im - reversed_im);
      auto t2 = vec<cur>::complex_multiply_imag(tmpre, tmpim, tre, tim);

      vec<cur>::store(ore + i, t1 + ore_i);
      vec<cur>::store(ore + i + size, ore_i - t1);
      vec<cur>::store(oim + i, t2 + oim_i);
      vec<cur>::store(oim + i + size, oim_i - t2);
    }
  } else {
#endif
    typedef __m256 cur;
    const uint32_t stride = 8;
    for (uint32_t i = 0; i < size; i += stride) {
      auto tre = vec<cur>::load(twiddle + i);
      auto tim = vec<cur>::load(twiddle + size + i);

      auto re = vec<cur>::load(scratch + i);
      auto im = vec<cur>::load(scratch + size + i);
      auto reversed_re = vec<cur>::load_reverse(scratch + size - i - stride + 1);
      auto reversed_im = vec<cur>::load_reverse(scratch + size + size - i - stride + 1);
      auto tmpre = 0.5f * (im + reversed_im);
      auto tmpim = -0.5f * (re - reversed_re);
      auto t1 = vec<cur>::complex_multiply_real(tmpre, tmpim, tre, tim);
      auto ore_i = 0.5f * (re + reversed_re);
      auto oim_i = 0.5f * (im - reversed_im);
      auto t2 = vec<cur>::complex_multiply_imag(tmpre, tmpim, tre, tim);

      vec<cur>::store(ore + i, t1 + ore_i);
      vec<cur>::store(ore + i + size, ore_i - t1);
      vec<cur>::store(oim + i, t2 + oim_i);
      vec<cur>::store(oim + i + size, oim_i - t2);
    }
#ifdef __AVX512F__
  }
#endif
  ore[0] = ore[size] = scratch[0];
  oim[0] = oim[size] = 0;
  ore[0] += scratch[size];
  ore[size] -= scratch[size];
}

void inv_real_fft_pow2_wrapper_ps(const real_plan *plan,
                                  const packed_complex_ps &inp,
                                  packed_real_ps &out) {
  uint32_t size = inp.N;
  if (size != out.real_N) {
    fprintf(stderr, "out size must be %ul", size * 2);
    abort();
  }
  size /= 2;
  auto *RESTRICTED_POINTER ore = plan->scratch;
  auto *RESTRICTED_POINTER oim = plan->scratch + size;
  auto *RESTRICTED_POINTER twiddle = plan->post_process_roots_of_unity;
  for (size_t i = 0; i < size; i += 8) {
    __m256 tre = _mm256_load_ps(twiddle + i);
    __m256 tim = -_mm256_load_ps(twiddle + size + i);  // conjugate to negate
    __m256 re = _mm256_load_ps(inp.re + i);
    __m256 im = _mm256_load_ps(inp.im + i);

    __m256 reversed_re =
        _mm256_permutevar8x32_ps(_mm256_loadu_ps(inp.re + size - i - 7),
                                 _mm256_set_epi32(0, 1, 2, 3, 4, 5, 6, 7));
    __m256 reversed_im =
        -_mm256_permutevar8x32_ps(_mm256_loadu_ps(inp.im + size - i - 7),
                                  _mm256_set_epi32(0, 1, 2, 3, 4, 5, 6, 7));

    __m256 xe_re = re + reversed_re;
    __m256 xe_im = im + reversed_im;
    __m256 xo_re = re - reversed_re;
    __m256 xo_im = im - reversed_im;
    __m256 t1 = vec<__m256>::complex_multiply_real(xo_re, xo_im, tre, tim);
    __m256 t2 = vec<__m256>::complex_multiply_imag(xo_re, xo_im, tre, tim);
    xo_re = -t2;
    xo_im = t1;
    _mm256_store_ps(ore + i, .5 * (xe_re + xo_re));
    _mm256_store_ps(oim + i, .5 * (xe_im + xo_im));
  }
  fwd_fft_pow2_ps(0, (complex_plan *)plan, oim, ore, out.im, out.re);
  out.scale(1.0f / (float)size);
}
