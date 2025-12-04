//
// Created by Vivek Chari on 1/1/24.
//

#ifndef FFT_TYPES_H
#define FFT_TYPES_H

#define SIMDE_ENABLE_NATIVE_ALIASES

#include <cassert>
#include <complex>
#include <cstring>

#include "simde/arm/neon.h"
#include "simde/x86/avx.h"
#include "simde/x86/avx2.h"
#include "simde/x86/fma.h"

#define RESTRICTED_POINTER __restrict__
#define FFT_ALIGNMENT 256

static inline __m256 stride2_load_odd(float *a) {
  __m256 x_lo = _mm256_loadu_ps(a + 1);
  __m256 x_hi = _mm256_loadu_ps(a + 8);
  __m256 x_b = _mm256_blend_ps(x_lo, x_hi, 0b10101010);
  __m256 y = _mm256_permutevar8x32_ps(
      x_b, _mm256_set_epi32(7, 5, 3, 1, 6, 4, 2, 0));
  return y;
}

static inline __m256 stride2_load_even(float *a) {
  __m256 x_lo = _mm256_loadu_ps(a);
  __m256 x_hi = _mm256_loadu_ps(a + 7);
  __m256 x_b = _mm256_blend_ps(x_lo, x_hi, 0b10101010);
  __m256 y = _mm256_permutevar8x32_ps(
      x_b, _mm256_set_epi32(7, 5, 3, 1, 6, 4, 2, 0));
  return y;
}

class packed_complex_ps {
 private:
  bool managed = true;
  uint32_t arr_len;
 public:
  uint32_t N;
  float *RESTRICTED_POINTER re;
  float *RESTRICTED_POINTER im;

  packed_complex_ps(uint32_t n, std::complex<float> *arr) {
    N = n;
    arr_len = ((N + 8 - 1) / 8) * 8;
    re = new (std::align_val_t(FFT_ALIGNMENT)) float[arr_len];
    im = new (std::align_val_t(FFT_ALIGNMENT)) float[arr_len];
    for(uint32_t i = 0; i < N; i++) {
      re[i] = reinterpret_cast<float *>(arr)[2 * i];
      im[i] = reinterpret_cast<float *>(arr)[2 * i + 1];
    }
  }

  explicit packed_complex_ps(uint32_t n) {
    N = n;
    arr_len = ((N + 8 - 1) / 8) * 8;
    re = new (std::align_val_t(FFT_ALIGNMENT)) float[arr_len];
    im = new (std::align_val_t(FFT_ALIGNMENT)) float[arr_len];
  }

  packed_complex_ps(uint32_t n, float *r, float *i) {
    N = n;
    arr_len = ((N + 8 - 1) / 8) * 8;
    re = r;
    im = i;
    managed = false;
  }

  void unpack_to(std::complex<float> *out) const {
    for (uint32_t i = 0; i < N; i++) {
      out[i].imag(im[i]);
      out[i].real(re[i]);
    }
  }

  void conjugate() const {
    for (uint32_t i = 0; i < N; i++)
      im[i] = -1 * im[i];
  }

  void scale(float factor) const {
    for (uint32_t i = 0; i < N; i++) {
      im[i] = factor * im[i];
      re[i] = factor * re[i];
    }
  }

  virtual ~packed_complex_ps() {
    if (managed) {
      ::operator delete[] (re, std::align_val_t(FFT_ALIGNMENT));
      ::operator delete[] (im, std::align_val_t(FFT_ALIGNMENT));
    }
  }
};

enum plan_types { COMPLEX_POW2, REAL_POW2, RADER, GENERIC };

// complex_plan
struct fft_plan {
  uint32_t n_stages;
  uint32_t stride;
  uint32_t radices[16];
  uint32_t iterations[16];
  uint32_t sizes[16];
  float *RESTRICTED_POINTER roots_of_unity[16];
  uint32_t *RESTRICTED_POINTER tensor_permutation;
  [[nodiscard]] virtual enum plan_types kind() const { return plan_types::GENERIC; };
  virtual ~fft_plan() {
    for (size_t i = 0; i < n_stages; i++) ::operator delete[] (roots_of_unity[i], std::align_val_t(FFT_ALIGNMENT));
    ::operator delete[] (tensor_permutation, std::align_val_t(FFT_ALIGNMENT));
  }
};

struct complex_plan : fft_plan {
  [[nodiscard]] enum plan_types kind() const override { return plan_types::COMPLEX_POW2; };
};

struct real_plan : fft_plan {
  uint32_t N;
  float *RESTRICTED_POINTER post_process_roots_of_unity;
  float *RESTRICTED_POINTER scratch;
  [[nodiscard]] enum plan_types kind() const override { return plan_types::REAL_POW2; };
  ~real_plan() {
    ::operator delete[] (scratch, std::align_val_t(FFT_ALIGNMENT));
    ::operator delete[] (post_process_roots_of_unity, std::align_val_t(FFT_ALIGNMENT));
  }
};

struct rader_plan : fft_plan {
  uint32_t N;
  uint32_t *RESTRICTED_POINTER input_permutation;
  packed_complex_ps *RESTRICTED_POINTER transformed_roots_of_unity;
  float *RESTRICTED_POINTER scratch;
  [[nodiscard]] enum plan_types kind() const override { return plan_types::RADER; };
  ~rader_plan() {
    ::operator delete[] (scratch, std::align_val_t(FFT_ALIGNMENT));
    ::operator delete[] (input_permutation, std::align_val_t(FFT_ALIGNMENT));
    delete transformed_roots_of_unity;
  }
};

class packed_real_ps : public packed_complex_ps {
 public:
  uint32_t real_N;
  packed_real_ps(size_t N, float *arr)
      : packed_complex_ps(N / 2, reinterpret_cast<std::complex<float> *>(arr)),
        real_N(N) {}
  explicit packed_real_ps(size_t N) : packed_complex_ps(N / 2), real_N(N) {}
//  void unpack_to(std::complex<float> *out) = delete;
  void unpack_to(float *out) const {
    for(size_t i = 0; i < N; i++) {
      out[2 * i] = re[i];
      out[2 * i + 1] = im[i];
    }
  };
};

#endif  // FFT_TYPES_H
