//
// Created by Vivek Chari on 1/7/24.
//

#ifndef FFT_VECTOR_KERNELS_H
#define FFT_VECTOR_KERNELS_H
#include "common/types.h"
#include "kernels.h"

void vec_ip_fwd_rad4_ps(uint32_t num_columns,
                        const float *RESTRICTED_POINTER tre,
                        const float *RESTRICTED_POINTER tim,
                        float *RESTRICTED_POINTER ire,
                        float *RESTRICTED_POINTER iim);

void vec_oop_fwd_rad4_ps(uint32_t stage, const fft_plan *p,
                         const float *RESTRICTED_POINTER ire,
                         const float *RESTRICTED_POINTER iim, float *ore,
                         float *oim);

void vec_oop_fwd_rad8_ps(uint32_t stage, const fft_plan *p,
                         const float *RESTRICTED_POINTER ire,
                         const float *RESTRICTED_POINTER iim, float *ore,
                         float *oim);

void vec_ip_fwd_rad8_ps(uint32_t num_columns,
                        const float *RESTRICTED_POINTER tre,
                        const float *RESTRICTED_POINTER tim,
                        float *RESTRICTED_POINTER ire,
                        float *RESTRICTED_POINTER iim);

template <typename T>
class vec {
 public:
  virtual T complex_multiply_real(T &, T &, T &, T &) = 0;
  virtual T complex_multiply_imag(T &, T &, T &, T &) = 0;
  virtual T load(float *) = 0;
  virtual T load(const float *) = 0;
  virtual void store(float *, T &) = 0;
  virtual T set1(float f) = 0;
};

template <>
class vec<__m128> {
 public:
  static inline __m128 complex_multiply_real(__m128 &a, __m128 &b, __m128 &c,
                                             __m128 &d) {
    return _mm_fnmadd_ps(b, d, a * c);
  };
  static inline __m128 complex_multiply_imag(__m128 &a, __m128 &b, __m128 &c,
                                             __m128 &d) {
    return _mm_fmadd_ps(b, c, a * d);
  };
  static inline __m128 load(float *p) { return _mm_load_ps(p); };
  static inline __m128 load(const float *p) { return _mm_load_ps(p); };
  static inline void store(float *p, __m128 a) { _mm_store_ps(p, a); };
  static inline __m128 set1(const float p) { return _mm_set1_ps(p); };
  static inline __m128 load_reverse(const float *p) {
    return _mm_permutevar_ps(_mm_loadu_ps(p), _mm_set_epi32(0, 1, 2, 3));
  };
};

template <>
class vec<__m256> {
 public:
  static inline __m256 complex_multiply_real(__m256 &a, __m256 &b, __m256 &c,
                                             __m256 &d) {
    return _mm256_fnmadd_ps(b, d, a * c);
  };
  static inline __m256 complex_multiply_imag(__m256 &a, __m256 &b, __m256 &c,
                                             __m256 &d) {
    return _mm256_fmadd_ps(b, c, a * d);
  };
  static inline __m256 load(float *p) { return _mm256_load_ps(p); };
  static inline __m256 load(const float *p) { return _mm256_load_ps(p); };
  static inline void store(float *p, __m256 a) { _mm256_store_ps(p, a); };
  static inline __m256 set1(const float p) { return _mm256_set1_ps(p); };
  static inline __m256 load_reverse(const float *p) {
    return _mm256_permutevar8x32_ps(_mm256_loadu_ps(p), _mm256_set_epi32(0, 1, 2, 3, 4, 5, 6, 7));
  };
};

#ifdef __AVX512F__
template <>
class vec<__m512> {
 public:
  static inline __m512 complex_multiply_real(__m512 &a, __m512 &b, __m512 &c,
                                             __m512 &d) {
    return _mm512_fnmadd_ps(b, d, a * c);
  };
  static inline __m512 complex_multiply_imag(__m512 &a, __m512 &b, __m512 &c,
                                             __m512 &d) {
    return _mm512_fmadd_ps(b, c, a * d);
  };
  static inline __m512 load(float *p) { return _mm512_load_ps(p); };
  static inline __m512 load(const float *p) { return _mm512_load_ps(p); };
  static inline void store(float *p, __m512 a) { _mm512_store_ps(p, a); };
  static inline __m512 set1(const float p) { return _mm512_set1_ps(p); };
  static inline __m512 load_reverse(const float *p) {
    return _mm512_permutexvar_ps(_mm512_set_epi32(0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15), _mm512_loadu_ps(p));
  };
};
#endif

template <typename T>
inline void scale_ip_fwd_rad4_ps(uint32_t stride,
                                 const float *RESTRICTED_POINTER tre,
                                 const float *RESTRICTED_POINTER tim,
                                 float *RESTRICTED_POINTER ire,
                                 float *RESTRICTED_POINTER iim) {
  T vec_tre0 = vec<T>::load(tre + stride * 0);
  T vec_tre1 = vec<T>::load(tre + stride * 1);
  T vec_tre2 = vec<T>::load(tre + stride * 2);
  T vec_tre3 = vec<T>::load(tre + stride * 3);
  T vec_tim0 = vec<T>::load(tim + stride * 0);
  T vec_tim1 = vec<T>::load(tim + stride * 1);
  T vec_tim2 = vec<T>::load(tim + stride * 2);
  T vec_tim3 = vec<T>::load(tim + stride * 3);

  T vec_ire0 = vec<T>::load(ire + stride * 0);
  T vec_ire1 = vec<T>::load(ire + stride * 1);
  T vec_ire2 = vec<T>::load(ire + stride * 2);
  T vec_ire3 = vec<T>::load(ire + stride * 3);
  T vec_iim0 = vec<T>::load(iim + stride * 0);
  T vec_iim1 = vec<T>::load(iim + stride * 1);
  T vec_iim2 = vec<T>::load(iim + stride * 2);
  T vec_iim3 = vec<T>::load(iim + stride * 3);

  T scaled_vec_ire0 =
      vec<T>::complex_multiply_real(vec_tre0, vec_tim0, vec_ire0, vec_iim0);
  T scaled_vec_ire1 =
      vec<T>::complex_multiply_real(vec_tre1, vec_tim1, vec_ire1, vec_iim1);
  T scaled_vec_ire2 =
      vec<T>::complex_multiply_real(vec_tre2, vec_tim2, vec_ire2, vec_iim2);
  T scaled_vec_ire3 =
      vec<T>::complex_multiply_real(vec_tre3, vec_tim3, vec_ire3, vec_iim3);

  T scaled_vec_iim0 =
      vec<T>::complex_multiply_imag(vec_tre0, vec_tim0, vec_ire0, vec_iim0);
  T scaled_vec_iim1 =
      vec<T>::complex_multiply_imag(vec_tre1, vec_tim1, vec_ire1, vec_iim1);
  T scaled_vec_iim2 =
      vec<T>::complex_multiply_imag(vec_tre2, vec_tim2, vec_ire2, vec_iim2);
  T scaled_vec_iim3 =
      vec<T>::complex_multiply_imag(vec_tre3, vec_tim3, vec_ire3, vec_iim3);

  T t1re = scaled_vec_ire0 + scaled_vec_ire2;
  T t1im = scaled_vec_iim0 + scaled_vec_iim2;
  T t3re = scaled_vec_ire0 - scaled_vec_ire2;
  T t3im = scaled_vec_iim0 - scaled_vec_iim2;

  T t2re = scaled_vec_ire1 + scaled_vec_ire3;
  T t2im = scaled_vec_iim1 + scaled_vec_iim3;
  T t4re = scaled_vec_ire1 - scaled_vec_ire3;
  T t4im = scaled_vec_iim1 - scaled_vec_iim3;

  T o0re = t1re + t2re;
  T o0im = t1im + t2im;

  T o1re = t3re + t4im;
  T o1im = t3im - t4re;

  T o2re = t1re - t2re;
  T o2im = t1im - t2im;

  T o3re = t3re - t4im;
  T o3im = t3im + t4re;

  vec<T>::store(ire + stride * 0, o0re);
  vec<T>::store(ire + stride * 1, o1re);
  vec<T>::store(ire + stride * 2, o2re);
  vec<T>::store(ire + stride * 3, o3re);

  vec<T>::store(iim + stride * 0, o0im);
  vec<T>::store(iim + stride * 1, o1im);
  vec<T>::store(iim + stride * 2, o2im);
  vec<T>::store(iim + stride * 3, o3im);
}

//generated by butterfly_gen.ml
template <typename T>
inline void scale_ip_fwd_rad8_ps(uint32_t stride,
                                 const float *RESTRICTED_POINTER tre,
                                 const float *RESTRICTED_POINTER tim,
                                 float *RESTRICTED_POINTER ire,
                                 float *RESTRICTED_POINTER iim) {
  T vec_tre0 = vec<T>::load(tre + stride * 0);
  T vec_tre1 = vec<T>::load(tre + stride * 1);
  T vec_tre2 = vec<T>::load(tre + stride * 2);
  T vec_tre3 = vec<T>::load(tre + stride * 3);
  T vec_tre4 = vec<T>::load(tre + stride * 4);
  T vec_tre5 = vec<T>::load(tre + stride * 5);
  T vec_tre6 = vec<T>::load(tre + stride * 6);
  T vec_tre7 = vec<T>::load(tre + stride * 7);
  T vec_tim0 = vec<T>::load(tim + stride * 0);
  T vec_tim1 = vec<T>::load(tim + stride * 1);
  T vec_tim2 = vec<T>::load(tim + stride * 2);
  T vec_tim3 = vec<T>::load(tim + stride * 3);
  T vec_tim4 = vec<T>::load(tim + stride * 4);
  T vec_tim5 = vec<T>::load(tim + stride * 5);
  T vec_tim6 = vec<T>::load(tim + stride * 6);
  T vec_tim7 = vec<T>::load(tim + stride * 7);

  T vec_ire0 = vec<T>::load(ire + stride * 0);
  T vec_ire1 = vec<T>::load(ire + stride * 1);
  T vec_ire2 = vec<T>::load(ire + stride * 2);
  T vec_ire3 = vec<T>::load(ire + stride * 3);
  T vec_ire4 = vec<T>::load(ire + stride * 4);
  T vec_ire5 = vec<T>::load(ire + stride * 5);
  T vec_ire6 = vec<T>::load(ire + stride * 6);
  T vec_ire7 = vec<T>::load(ire + stride * 7);

  T vec_iim0 = vec<T>::load(iim + stride * 0);
  T vec_iim1 = vec<T>::load(iim + stride * 1);
  T vec_iim2 = vec<T>::load(iim + stride * 2);
  T vec_iim3 = vec<T>::load(iim + stride * 3);
  T vec_iim4 = vec<T>::load(iim + stride * 4);
  T vec_iim5 = vec<T>::load(iim + stride * 5);
  T vec_iim6 = vec<T>::load(iim + stride * 6);
  T vec_iim7 = vec<T>::load(iim + stride * 7);

  T scaled_vec_ire0 =
      vec<T>::complex_multiply_real(vec_tre0, vec_tim0, vec_ire0, vec_iim0);
  T scaled_vec_ire1 =
      vec<T>::complex_multiply_real(vec_tre1, vec_tim1, vec_ire1, vec_iim1);
  T scaled_vec_ire2 =
      vec<T>::complex_multiply_real(vec_tre2, vec_tim2, vec_ire2, vec_iim2);
  T scaled_vec_ire3 =
      vec<T>::complex_multiply_real(vec_tre3, vec_tim3, vec_ire3, vec_iim3);
  T scaled_vec_ire4 =
      vec<T>::complex_multiply_real(vec_tre4, vec_tim4, vec_ire4, vec_iim4);
  T scaled_vec_ire5 =
      vec<T>::complex_multiply_real(vec_tre5, vec_tim5, vec_ire5, vec_iim5);
  T scaled_vec_ire6 =
      vec<T>::complex_multiply_real(vec_tre6, vec_tim6, vec_ire6, vec_iim6);
  T scaled_vec_ire7 =
      vec<T>::complex_multiply_real(vec_tre7, vec_tim7, vec_ire7, vec_iim7);

  T scaled_vec_iim0 =
      vec<T>::complex_multiply_imag(vec_tre0, vec_tim0, vec_ire0, vec_iim0);
  T scaled_vec_iim1 =
      vec<T>::complex_multiply_imag(vec_tre1, vec_tim1, vec_ire1, vec_iim1);
  T scaled_vec_iim2 =
      vec<T>::complex_multiply_imag(vec_tre2, vec_tim2, vec_ire2, vec_iim2);
  T scaled_vec_iim3 =
      vec<T>::complex_multiply_imag(vec_tre3, vec_tim3, vec_ire3, vec_iim3);
  T scaled_vec_iim4 =
      vec<T>::complex_multiply_imag(vec_tre4, vec_tim4, vec_ire4, vec_iim4);
  T scaled_vec_iim5 =
      vec<T>::complex_multiply_imag(vec_tre5, vec_tim5, vec_ire5, vec_iim5);
  T scaled_vec_iim6 =
      vec<T>::complex_multiply_imag(vec_tre6, vec_tim6, vec_ire6, vec_iim6);
  T scaled_vec_iim7 =
      vec<T>::complex_multiply_imag(vec_tre7, vec_tim7, vec_ire7, vec_iim7);

  T t1re = scaled_vec_ire0 + scaled_vec_ire4;
  T t2re = scaled_vec_ire1 + scaled_vec_ire5;
  T t3re = scaled_vec_ire2 + scaled_vec_ire6;
  T t4re = scaled_vec_ire3 + scaled_vec_ire7;

  T t5re = scaled_vec_ire0 - scaled_vec_ire4;
  T t6re = scaled_vec_ire1 - scaled_vec_ire5;
  T t7re = scaled_vec_ire2 - scaled_vec_ire6;
  T t8re = scaled_vec_ire3 - scaled_vec_ire7;

  T t1im = scaled_vec_iim0 + scaled_vec_iim4;
  T t2im = scaled_vec_iim1 + scaled_vec_iim5;
  T t3im = scaled_vec_iim2 + scaled_vec_iim6;
  T t4im = scaled_vec_iim3 + scaled_vec_iim7;

  T t5im = scaled_vec_iim0 - scaled_vec_iim4;
  T t6im = scaled_vec_iim1 - scaled_vec_iim5;
  T t7im = scaled_vec_iim2 - scaled_vec_iim6;
  T t8im = scaled_vec_iim3 - scaled_vec_iim7;
  T q1re = t1re + t3re;
  T q2re = t2re + t4re;
  T q3re = t1re - t3re;
  T q4re = t2re - t4re;
  T q5re = t5re;
  T q6re = (t6re + t8re) * vec<T>::set1(ONEOVER_SQRT2_FLOAT);
  T q7re = t7re;
  T q8re = (t6re - t8re) * vec<T>::set1(ONEOVER_SQRT2_FLOAT);
  T q1im = t1im + t3im;
  T q2im = t2im + t4im;
  T q3im = t1im - t3im;
  T q4im = t2im - t4im;
  T q5im = t5im;
  T q6im = (t6im + t8im) * vec<T>::set1(ONEOVER_SQRT2_FLOAT);
  T q7im = t7im;
  T q8im = (t6im - t8im) * vec<T>::set1(ONEOVER_SQRT2_FLOAT);
  T s1re = q1re + q2re;
  T s1im = q1im + q2im;
  T s2re = q1re - q2re;
  T s2im = q1im - q2im;
  T s3re = q3re + q4im;
  T s3im = q3im - q4re;
  T s4re = q3re - q4im;
  T s4im = q3im + q4re;
  T s5re = q5re + q6im;
  T s5im = q5im - q6re;
  T s6re = q5re - q6im;
  T s6im = q5im + q6re;
  T s7re = q8re + q7im;
  T s7im = q8im - q7re;
  T s8re = q8re - q7im;
  T s8im = q8im + q7re;

  T o0re = s1re;
  T o1re = s5re + s7re;
  T o2re = s3re;
  T o3re = s5re - s7re;
  T o4re = s2re;
  T o5re = s6re - s8re;
  T o6re = s4re;
  T o7re = s6re + s8re;

  vec<T>::store(ire + stride * 0, o0re);
  vec<T>::store(ire + stride * 1, o1re);
  vec<T>::store(ire + stride * 2, o2re);
  vec<T>::store(ire + stride * 3, o3re);
  vec<T>::store(ire + stride * 4, o4re);
  vec<T>::store(ire + stride * 5, o5re);
  vec<T>::store(ire + stride * 6, o6re);
  vec<T>::store(ire + stride * 7, o7re);
  T o0im = s1im;
  T o1im = s5im + s7im;
  T o2im = s3im;
  T o3im = s5im - s7im;
  T o4im = s2im;
  T o5im = s6im - s8im;
  T o6im = s4im;
  T o7im = s6im + s8im;

  vec<T>::store(iim + stride * 0, o0im);
  vec<T>::store(iim + stride * 1, o1im);
  vec<T>::store(iim + stride * 2, o2im);
  vec<T>::store(iim + stride * 3, o3im);
  vec<T>::store(iim + stride * 4, o4im);
  vec<T>::store(iim + stride * 5, o5im);
  vec<T>::store(iim + stride * 6, o6im);
  vec<T>::store(iim + stride * 7, o7im);
}

#endif  // FFT_VECTOR_KERNELS_H
