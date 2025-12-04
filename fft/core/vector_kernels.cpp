//
// Created by Vivek Chari on 1/7/24.
//

#include "vector_kernels.h"

#ifdef __ARM_NEON__
static inline void copy_transpose8x8(const uint32_t row_stride, __m256 &row0,
                                     __m256 &row1, __m256 &row2, __m256 &row3,
                                     __m256 &row4, __m256 &row5, __m256 &row6,
                                     __m256 &row7,
                                     float *RESTRICTED_POINTER out1,
                                     float *RESTRICTED_POINTER out2) {
  float32x4_t r0a = _mm256_castps256_ps128(row0);
  float32x4_t r0b = _mm256_extractf128_ps(row0, 1);
  float32x4_t r1a = _mm256_castps256_ps128(row1);
  float32x4_t r1b = _mm256_extractf128_ps(row1, 1);
  float32x4_t r2a = _mm256_castps256_ps128(row2);
  float32x4_t r2b = _mm256_extractf128_ps(row2, 1);
  float32x4_t r3a = _mm256_castps256_ps128(row3);
  float32x4_t r3b = _mm256_extractf128_ps(row3, 1);
  float32x4_t r4a = _mm256_castps256_ps128(row4);
  float32x4_t r4b = _mm256_extractf128_ps(row4, 1);
  float32x4_t r5a = _mm256_castps256_ps128(row5);
  float32x4_t r5b = _mm256_extractf128_ps(row5, 1);
  float32x4_t r6a = _mm256_castps256_ps128(row6);
  float32x4_t r6b = _mm256_extractf128_ps(row6, 1);
  float32x4_t r7a = _mm256_castps256_ps128(row7);
  float32x4_t r7b = _mm256_extractf128_ps(row7, 1);

  float32x4_t row0a = vtrn1q_f32(r0a, r1a);
  float32x4_t row0b = vtrn1q_f32(r0b, r1b);
  float32x4_t row1a = vtrn2q_f32(r0a, r1a);
  float32x4_t row1b = vtrn2q_f32(r0b, r1b);
  float32x4_t row2a = vtrn1q_f32(r2a, r3a);
  float32x4_t row2b = vtrn1q_f32(r2b, r3b);
  float32x4_t row3a = vtrn2q_f32(r2a, r3a);
  float32x4_t row3b = vtrn2q_f32(r2b, r3b);
  float32x4_t row4a = vtrn1q_f32(r4a, r5a);
  float32x4_t row4b = vtrn1q_f32(r4b, r5b);
  float32x4_t row5a = vtrn2q_f32(r4a, r5a);
  float32x4_t row5b = vtrn2q_f32(r4b, r5b);
  float32x4_t row6a = vtrn1q_f32(r6a, r7a);
  float32x4_t row6b = vtrn1q_f32(r6b, r7b);
  float32x4_t row7a = vtrn2q_f32(r6a, r7a);
  float32x4_t row7b = vtrn2q_f32(r6b, r7b);

  r0a = vtrn1q_f64(row0a, row2a);
  r0b = vtrn1q_f64(row0b, row2b);
  r1a = vtrn1q_f64(row1a, row3a);
  r1b = vtrn1q_f64(row1b, row3b);
  r2a = vtrn2q_f64(row0a, row2a);
  r2b = vtrn2q_f64(row0b, row2b);
  r3a = vtrn2q_f64(row1a, row3a);
  r3b = vtrn2q_f64(row1b, row3b);
  r4a = vtrn1q_f64(row4a, row6a);
  r4b = vtrn1q_f64(row4b, row6b);
  r5a = vtrn1q_f64(row5a, row7a);
  r5b = vtrn1q_f64(row5b, row7b);
  r6a = vtrn2q_f64(row4a, row6a);
  r6b = vtrn2q_f64(row4b, row6b);
  r7a = vtrn2q_f64(row5a, row7a);
  r7b = vtrn2q_f64(row5b, row7b);

  vst1q_f32(out1 + 0 * row_stride + 0, r0a);
  vst1q_f32(out1 + 0 * row_stride + 4, r4a);
  vst1q_f32(out1 + 1 * row_stride + 0, r1a);
  vst1q_f32(out1 + 1 * row_stride + 4, r5a);
  vst1q_f32(out1 + 2 * row_stride + 0, r2a);
  vst1q_f32(out1 + 2 * row_stride + 4, r6a);
  vst1q_f32(out1 + 3 * row_stride + 0, r3a);
  vst1q_f32(out1 + 3 * row_stride + 4, r7a);
  vst1q_f32(out2 + 0 * row_stride + 0, r0b);
  vst1q_f32(out2 + 0 * row_stride + 4, r4b);
  vst1q_f32(out2 + 1 * row_stride + 0, r1b);
  vst1q_f32(out2 + 1 * row_stride + 4, r5b);
  vst1q_f32(out2 + 2 * row_stride + 0, r2b);
  vst1q_f32(out2 + 2 * row_stride + 4, r6b);
  vst1q_f32(out2 + 3 * row_stride + 0, r3b);
  vst1q_f32(out2 + 3 * row_stride + 4, r7b);
}
static inline void copy_transpose4x4(const uint32_t output_stride, __m128 &r0,
                                     __m128 &r1, __m128 &r2, __m128 &r3,
                                     float *RESTRICTED_POINTER out) {
  float32x4x2_t row01 = vtrnq_f32(r0, r1);
  float32x4x2_t row23 = vtrnq_f32(r2, r3);
  vst1q_f32(out + 0 * output_stride, vcombine_f32(vget_low_f32(row01.val[0]),
                                                  vget_low_f32(row23.val[0])));
  vst1q_f32(out + 1 * output_stride, vcombine_f32(vget_low_f32(row01.val[1]),
                                                  vget_low_f32(row23.val[1])));
  vst1q_f32(out + 2 * output_stride, vcombine_f32(vget_high_f32(row01.val[0]),
                                                  vget_high_f32(row23.val[0])));
  vst1q_f32(out + 3 * output_stride, vcombine_f32(vget_high_f32(row01.val[1]),
                                                  vget_high_f32(row23.val[1])));
}
static inline void copy_transpose4x8(const uint32_t output_stride, __m256 &r0,
                                     __m256 &r1, __m256 &r2, __m256 &r3,
                                     float *RESTRICTED_POINTER out_block1,
                                     float *RESTRICTED_POINTER out_block2) {
  __m128 r0a = _mm256_castps256_ps128(r0);
  __m128 r1a = _mm256_castps256_ps128(r1);
  __m128 r2a = _mm256_castps256_ps128(r2);
  __m128 r3a = _mm256_castps256_ps128(r3);

  __m128 r0b = _mm256_extractf128_ps(r0, 1);
  __m128 r1b = _mm256_extractf128_ps(r1, 1);
  __m128 r2b = _mm256_extractf128_ps(r2, 1);
  __m128 r3b = _mm256_extractf128_ps(r3, 1);

  float32x4x2_t row01a = vtrnq_f32(r0a, r1a);
  float32x4x2_t row23a = vtrnq_f32(r2a, r3a);
  float32x4x2_t row01b = vtrnq_f32(r0b, r1b);
  float32x4x2_t row23b = vtrnq_f32(r2b, r3b);
  vst1q_f32(
      out_block1 + 0 * output_stride,
      vcombine_f32(vget_low_f32(row01a.val[0]), vget_low_f32(row23a.val[0])));
  vst1q_f32(
      out_block1 + 1 * output_stride,
      vcombine_f32(vget_low_f32(row01a.val[1]), vget_low_f32(row23a.val[1])));
  vst1q_f32(
      out_block1 + 2 * output_stride,
      vcombine_f32(vget_high_f32(row01a.val[0]), vget_high_f32(row23a.val[0])));
  vst1q_f32(
      out_block1 + 3 * output_stride,
      vcombine_f32(vget_high_f32(row01a.val[1]), vget_high_f32(row23a.val[1])));
  vst1q_f32(
      out_block2 + 0 * output_stride,
      vcombine_f32(vget_low_f32(row01b.val[0]), vget_low_f32(row23b.val[0])));
  vst1q_f32(
      out_block2 + 1 * output_stride,
      vcombine_f32(vget_low_f32(row01b.val[1]), vget_low_f32(row23b.val[1])));
  vst1q_f32(
      out_block2 + 2 * output_stride,
      vcombine_f32(vget_high_f32(row01b.val[0]), vget_high_f32(row23b.val[0])));
  vst1q_f32(
      out_block2 + 3 * output_stride,
      vcombine_f32(vget_high_f32(row01b.val[1]), vget_high_f32(row23b.val[1])));
}
static inline void copy_transpose8x4(const uint32_t output_stride, __m128 &r0,
                                     __m128 &r1, __m128 &r2, __m128 &r3,
                                     __m128 &r4, __m128 &r5, __m128 &r6,
                                     __m128 &r7,
                                     float *RESTRICTED_POINTER out) {
  float32x4x2_t row01a = vtrnq_f32(r0, r1);
  float32x4x2_t row23a = vtrnq_f32(r2, r3);
  float32x4x2_t row01b = vtrnq_f32(r4, r5);
  float32x4x2_t row23b = vtrnq_f32(r6, r7);
  vst1q_f32(out + 0 * output_stride, vcombine_f32(vget_low_f32(row01a.val[0]),
                                                  vget_low_f32(row23a.val[0])));
  vst1q_f32(
      out + 0 * output_stride + 4,
      vcombine_f32(vget_low_f32(row01b.val[0]), vget_low_f32(row23b.val[0])));
  vst1q_f32(out + 1 * output_stride, vcombine_f32(vget_low_f32(row01a.val[1]),
                                                  vget_low_f32(row23a.val[1])));
  vst1q_f32(
      out + 1 * output_stride + 4,
      vcombine_f32(vget_low_f32(row01b.val[1]), vget_low_f32(row23b.val[1])));
  vst1q_f32(
      out + 2 * output_stride,
      vcombine_f32(vget_high_f32(row01a.val[0]), vget_high_f32(row23a.val[0])));
  vst1q_f32(
      out + 2 * output_stride + 4,
      vcombine_f32(vget_high_f32(row01b.val[0]), vget_high_f32(row23b.val[0])));
  vst1q_f32(
      out + 3 * output_stride,
      vcombine_f32(vget_high_f32(row01a.val[1]), vget_high_f32(row23a.val[1])));
  vst1q_f32(
      out + 3 * output_stride + 4,
      vcombine_f32(vget_high_f32(row01b.val[1]), vget_high_f32(row23b.val[1])));
}
#else
static inline void copy_transpose8x8(const uint32_t output_stride, __m256 row0,
                                     __m256 row1, __m256 row2, __m256 row3,
                                     __m256 row4, __m256 row5, __m256 row6,
                                     __m256 row7,
                                     float *RESTRICTED_POINTER out1,
                                     float *RESTRICTED_POINTER out2) {
  __m256 t0, t1, t2, t3, t4, t5, t6, t7;

  __m256 r0 = _mm256_insertf128_ps(row0, _mm256_castps256_ps128(row4), 1);
  __m256 r1 = _mm256_insertf128_ps(row1, _mm256_castps256_ps128(row5), 1);
  __m256 r2 = _mm256_insertf128_ps(row2, _mm256_castps256_ps128(row6), 1);
  __m256 r3 = _mm256_insertf128_ps(row3, _mm256_castps256_ps128(row7), 1);
  __m256 r4 = _mm256_insertf128_ps(
      _mm256_castps128_ps256(_mm256_extractf128_ps(row0, 1)),
      _mm256_extractf128_ps(row4, 1), 1);
  __m256 r5 = _mm256_insertf128_ps(
      _mm256_castps128_ps256(_mm256_extractf128_ps(row1, 1)),
      _mm256_extractf128_ps(row5, 1), 1);
  __m256 r6 = _mm256_insertf128_ps(
      _mm256_castps128_ps256(_mm256_extractf128_ps(row2, 1)),
      _mm256_extractf128_ps(row6, 1), 1);
  __m256 r7 = _mm256_insertf128_ps(
      _mm256_castps128_ps256(_mm256_extractf128_ps(row3, 1)),
      _mm256_extractf128_ps(row7, 1), 1);

  t0 = _mm256_unpacklo_ps(r0, r1);
  t1 = _mm256_unpackhi_ps(r0, r1);
  t2 = _mm256_unpacklo_ps(r2, r3);
  t3 = _mm256_unpackhi_ps(r2, r3);
  t4 = _mm256_unpacklo_ps(r4, r5);
  t5 = _mm256_unpackhi_ps(r4, r5);
  t6 = _mm256_unpacklo_ps(r6, r7);
  t7 = _mm256_unpackhi_ps(r6, r7);

  __m256 v;

  v = _mm256_shuffle_ps(t0, t2, 0x4E);
  r0 = _mm256_blend_ps(t0, v, 0xCC);
  r1 = _mm256_blend_ps(t2, v, 0x33);
  v = _mm256_shuffle_ps(t1, t3, 0x4E);
  r2 = _mm256_blend_ps(t1, v, 0xCC);
  r3 = _mm256_blend_ps(t3, v, 0x33);
  v = _mm256_shuffle_ps(t4, t6, 0x4E);
  r4 = _mm256_blend_ps(t4, v, 0xCC);
  r5 = _mm256_blend_ps(t6, v, 0x33);
  v = _mm256_shuffle_ps(t5, t7, 0x4E);
  r6 = _mm256_blend_ps(t5, v, 0xCC);
  r7 = _mm256_blend_ps(t7, v, 0x33);
  _mm256_store_ps(&out1[0 * output_stride], r0);
  _mm256_store_ps(&out1[1 * output_stride], r1);
  _mm256_store_ps(&out1[2 * output_stride], r2);
  _mm256_store_ps(&out1[3 * output_stride], r3);
  _mm256_store_ps(&out2[0 * output_stride], r4);
  _mm256_store_ps(&out2[1 * output_stride], r5);
  _mm256_store_ps(&out2[2 * output_stride], r6);
  _mm256_store_ps(&out2[3 * output_stride], r7);
}
static inline void copy_transpose4x8(const uint32_t output_stride, __m256 &r0,
                                     __m256 &r1, __m256 &r2, __m256 &r3,
                                     float *RESTRICTED_POINTER out_block1,
                                     float *RESTRICTED_POINTER out_block2) {
  __m256 trans0 = _mm256_shuffle_ps(r0, r1, 0x44);
  __m256 trans2 = _mm256_shuffle_ps(r0, r1, 0xEE);
  __m256 trans1 = _mm256_shuffle_ps(r2, r3, 0x44);
  __m256 trans3 = _mm256_shuffle_ps(r2, r3, 0xEE);
  r0 = _mm256_shuffle_ps(trans0, trans1, 0x88);
  r1 = _mm256_shuffle_ps(trans0, trans1, 0xDD);
  r2 = _mm256_shuffle_ps(trans2, trans3, 0x88);
  r3 = _mm256_shuffle_ps(trans2, trans3, 0xDD);
  _mm_store_ps(out_block1 + 0 * output_stride, _mm256_castps256_ps128(r0));
  _mm_store_ps(out_block1 + 1 * output_stride, _mm256_castps256_ps128(r1));
  _mm_store_ps(out_block1 + 2 * output_stride, _mm256_castps256_ps128(r2));
  _mm_store_ps(out_block1 + 3 * output_stride, _mm256_castps256_ps128(r3));

  _mm_store_ps(out_block2 + 0 * output_stride, _mm256_extractf128_ps(r0, 1));
  _mm_store_ps(out_block2 + 1 * output_stride, _mm256_extractf128_ps(r1, 1));
  _mm_store_ps(out_block2 + 2 * output_stride, _mm256_extractf128_ps(r2, 1));
  _mm_store_ps(out_block2 + 3 * output_stride, _mm256_extractf128_ps(r3, 1));
}
static inline void copy_transpose4x4(const uint32_t output_stride, __m128 &r0,
                                     __m128 &r1, __m128 &r2, __m128 &r3,
                                     float *RESTRICTED_POINTER out) {
  __m128 T0re = _mm_unpacklo_ps(r0, r1);
  __m128 T1re = _mm_unpacklo_ps(r2, r3);
  __m128 T2re = _mm_unpackhi_ps(r0, r1);
  __m128 T3re = _mm_unpackhi_ps(r2, r3);
  _mm_store_ps(out + 0 * output_stride, _mm_movelh_ps(T0re, T1re));
  _mm_store_ps(out + 1 * output_stride, _mm_movehl_ps(T1re, T0re));
  _mm_store_ps(out + 2 * output_stride, _mm_movelh_ps(T2re, T3re));
  _mm_store_ps(out + 3 * output_stride, _mm_movehl_ps(T3re, T2re));
}

static inline void copy_transpose8x4(const uint32_t output_stride, __m128 &r0,
                                     __m128 &r1, __m128 &r2, __m128 &r3,
                                     __m128 &r4, __m128 &r5, __m128 &r6,
                                     __m128 &r7,
                                     float *RESTRICTED_POINTER out) {
  __m256 row0 = _mm256_setr_m128(r0, r4);
  __m256 row1 = _mm256_setr_m128(r1, r5);
  __m256 row2 = _mm256_setr_m128(r2, r6);
  __m256 row3 = _mm256_setr_m128(r3, r7);
  __m256 tmp0 = _mm256_shuffle_ps(row0, row1, 0x44);
  __m256 tmp2 = _mm256_shuffle_ps(row0, row1, 0xEE);
  __m256 tmp1 = _mm256_shuffle_ps(row2, row3, 0x44);
  __m256 tmp3 = _mm256_shuffle_ps(row2, row3, 0xEE);
  row0 = _mm256_shuffle_ps(tmp0, tmp1, 0x88);
  row1 = _mm256_shuffle_ps(tmp0, tmp1, 0xDD);
  row2 = _mm256_shuffle_ps(tmp2, tmp3, 0x88);
  row3 = _mm256_shuffle_ps(tmp2, tmp3, 0xDD);

  _mm256_store_ps(out + 0 * output_stride, row0);
  _mm256_store_ps(out + 1 * output_stride, row1);
  _mm256_store_ps(out + 2 * output_stride, row2);
  _mm256_store_ps(out + 3 * output_stride, row3);
}
#endif

static inline void avx_oop_fwd_rad4_ps(
    const uint32_t in_stride, const uint32_t out_stride,
    const float *RESTRICTED_POINTER ire, const float *RESTRICTED_POINTER iim,
    float *RESTRICTED_POINTER ore1, float *RESTRICTED_POINTER oim1,
    float *RESTRICTED_POINTER ore2, float *RESTRICTED_POINTER oim2) {
  __m256 vec_ire0 = vec<__m256>::load(ire + in_stride * 0);
  __m256 vec_ire1 = vec<__m256>::load(ire + in_stride * 1);
  __m256 vec_ire2 = vec<__m256>::load(ire + in_stride * 2);
  __m256 vec_ire3 = vec<__m256>::load(ire + in_stride * 3);
  __m256 vec_iim0 = vec<__m256>::load(iim + in_stride * 0);
  __m256 vec_iim1 = vec<__m256>::load(iim + in_stride * 1);
  __m256 vec_iim2 = vec<__m256>::load(iim + in_stride * 2);
  __m256 vec_iim3 = vec<__m256>::load(iim + in_stride * 3);

  __m256 t1re = vec_ire0 + vec_ire2;
  __m256 t1im = vec_iim0 + vec_iim2;
  __m256 t3re = vec_ire0 - vec_ire2;
  __m256 t3im = vec_iim0 - vec_iim2;

  __m256 t2re = vec_ire1 + vec_ire3;
  __m256 t2im = vec_iim1 + vec_iim3;
  __m256 t4re = vec_ire1 - vec_ire3;
  __m256 t4im = vec_iim1 - vec_iim3;

  __m256 o0re = t1re + t2re;
  __m256 o0im = t1im + t2im;

  __m256 o1re = t3re + t4im;
  __m256 o1im = t3im - t4re;

  __m256 o2re = t1re - t2re;
  __m256 o2im = t1im - t2im;

  __m256 o3re = t3re - t4im;
  __m256 o3im = t3im + t4re;

  copy_transpose4x8(out_stride, o0re, o1re, o2re, o3re, ore1, ore2);
  copy_transpose4x8(out_stride, o0im, o1im, o2im, o3im, oim1, oim2);
}

static inline void sse_oop_fwd_rad4_ps(const uint32_t in_stride,
                                       const uint32_t out_stride,
                                       const float *RESTRICTED_POINTER ire,
                                       const float *RESTRICTED_POINTER iim,
                                       float *RESTRICTED_POINTER ore,
                                       float *RESTRICTED_POINTER oim) {
  __m128 vec_ire0 = vec<__m128>::load(ire + in_stride * 0);
  __m128 vec_ire1 = vec<__m128>::load(ire + in_stride * 1);
  __m128 vec_ire2 = vec<__m128>::load(ire + in_stride * 2);
  __m128 vec_ire3 = vec<__m128>::load(ire + in_stride * 3);
  __m128 vec_iim0 = vec<__m128>::load(iim + in_stride * 0);
  __m128 vec_iim1 = vec<__m128>::load(iim + in_stride * 1);
  __m128 vec_iim2 = vec<__m128>::load(iim + in_stride * 2);
  __m128 vec_iim3 = vec<__m128>::load(iim + in_stride * 3);

  __m128 t1re = vec_ire0 + vec_ire2;
  __m128 t1im = vec_iim0 + vec_iim2;
  __m128 t3re = vec_ire0 - vec_ire2;
  __m128 t3im = vec_iim0 - vec_iim2;

  __m128 t2re = vec_ire1 + vec_ire3;
  __m128 t2im = vec_iim1 + vec_iim3;
  __m128 t4re = vec_ire1 - vec_ire3;
  __m128 t4im = vec_iim1 - vec_iim3;

  __m128 o0re = t1re + t2re;
  __m128 o0im = t1im + t2im;

  __m128 o1re = t3re + t4im;
  __m128 o1im = t3im - t4re;

  __m128 o2re = t1re - t2re;
  __m128 o2im = t1im - t2im;

  __m128 o3re = t3re - t4im;
  __m128 o3im = t3im + t4re;

  copy_transpose4x4(out_stride, o0re, o1re, o2re, o3re, ore);
  copy_transpose4x4(out_stride, o0im, o1im, o2im, o3im, oim);
}

static inline void sse_oop_fwd_rad8_ps(const uint32_t in_stride,
                                       const uint32_t out_stride,
                                       const float *RESTRICTED_POINTER ire,
                                       const float *RESTRICTED_POINTER iim,
                                       float *RESTRICTED_POINTER ore,
                                       float *RESTRICTED_POINTER oim) {
  __m128 vec_ire0 = vec<__m128>::load(ire + in_stride * 0);
  __m128 vec_ire1 = vec<__m128>::load(ire + in_stride * 1);
  __m128 vec_ire2 = vec<__m128>::load(ire + in_stride * 2);
  __m128 vec_ire3 = vec<__m128>::load(ire + in_stride * 3);
  __m128 vec_ire4 = vec<__m128>::load(ire + in_stride * 4);
  __m128 vec_ire5 = vec<__m128>::load(ire + in_stride * 5);
  __m128 vec_ire6 = vec<__m128>::load(ire + in_stride * 6);
  __m128 vec_ire7 = vec<__m128>::load(ire + in_stride * 7);

  __m128 vec_iim0 = vec<__m128>::load(iim + in_stride * 0);
  __m128 vec_iim1 = vec<__m128>::load(iim + in_stride * 1);
  __m128 vec_iim2 = vec<__m128>::load(iim + in_stride * 2);
  __m128 vec_iim3 = vec<__m128>::load(iim + in_stride * 3);
  __m128 vec_iim4 = vec<__m128>::load(iim + in_stride * 4);
  __m128 vec_iim5 = vec<__m128>::load(iim + in_stride * 5);
  __m128 vec_iim6 = vec<__m128>::load(iim + in_stride * 6);
  __m128 vec_iim7 = vec<__m128>::load(iim + in_stride * 7);

  __m128 t1re = vec_ire0 + vec_ire4;
  __m128 t2re = vec_ire1 + vec_ire5;
  __m128 t3re = vec_ire2 + vec_ire6;
  __m128 t4re = vec_ire3 + vec_ire7;
  __m128 t5re = vec_ire0 - vec_ire4;
  __m128 t6re = vec_ire1 - vec_ire5;
  __m128 t7re = vec_ire2 - vec_ire6;
  __m128 t8re = vec_ire3 - vec_ire7;
  __m128 t1im = vec_iim0 + vec_iim4;
  __m128 t2im = vec_iim1 + vec_iim5;
  __m128 t3im = vec_iim2 + vec_iim6;
  __m128 t4im = vec_iim3 + vec_iim7;
  __m128 t5im = vec_iim0 - vec_iim4;
  __m128 t6im = vec_iim1 - vec_iim5;
  __m128 t7im = vec_iim2 - vec_iim6;
  __m128 t8im = vec_iim3 - vec_iim7;
  __m128 q1re = t1re + t3re;
  __m128 q2re = t2re + t4re;
  __m128 q3re = t1re - t3re;
  __m128 q4re = t2re - t4re;
  __m128 q5re = t5re;
  __m128 q6re = (t6re + t8re) * vec<__m128>::set1(ONEOVER_SQRT2_FLOAT);
  __m128 q7re = t7re;
  __m128 q8re = (t6re - t8re) * vec<__m128>::set1(ONEOVER_SQRT2_FLOAT);
  __m128 q1im = t1im + t3im;
  __m128 q2im = t2im + t4im;
  __m128 q3im = t1im - t3im;
  __m128 q4im = t2im - t4im;
  __m128 q5im = t5im;
  __m128 q6im = (t6im + t8im) * vec<__m128>::set1(ONEOVER_SQRT2_FLOAT);
  __m128 q7im = t7im;
  __m128 q8im = (t6im - t8im) * vec<__m128>::set1(ONEOVER_SQRT2_FLOAT);
  __m128 s1re = q1re + q2re;
  __m128 s1im = q1im + q2im;
  __m128 s2re = q1re - q2re;
  __m128 s2im = q1im - q2im;
  __m128 s3re = q3re + q4im;
  __m128 s3im = q3im - q4re;
  __m128 s4re = q3re - q4im;
  __m128 s4im = q3im + q4re;
  __m128 s5re = q5re + q6im;
  __m128 s5im = q5im - q6re;
  __m128 s6re = q5re - q6im;
  __m128 s6im = q5im + q6re;
  __m128 s7re = q8re + q7im;
  __m128 s7im = q8im - q7re;
  __m128 s8re = q8re - q7im;
  __m128 s8im = q8im + q7re;

  __m128 ore0 = s1re;
  __m128 ore1 = s5re + s7re;
  __m128 ore2 = s3re;
  __m128 ore3 = s5re - s7re;
  __m128 ore4 = s2re;
  __m128 ore5 = s6re - s8re;
  __m128 ore6 = s4re;
  __m128 ore7 = s6re + s8re;
  __m128 oim0 = s1im;
  __m128 oim1 = s5im + s7im;
  __m128 oim2 = s3im;
  __m128 oim3 = s5im - s7im;
  __m128 oim4 = s2im;
  __m128 oim5 = s6im - s8im;
  __m128 oim6 = s4im;
  __m128 oim7 = s6im + s8im;
  copy_transpose8x4(out_stride, ore0, ore1, ore2, ore3, ore4, ore5, ore6, ore7,
                    ore);
  copy_transpose8x4(out_stride, oim0, oim1, oim2, oim3, oim4, oim5, oim6, oim7,
                    oim);
}

static inline void avx_oop_fwd_rad8_ps(
    const uint32_t in_stride, const uint32_t out_stride,
    const float *RESTRICTED_POINTER ire, const float *RESTRICTED_POINTER iim,
    float *RESTRICTED_POINTER outre1, float *RESTRICTED_POINTER outim1,
    float *RESTRICTED_POINTER outre2, float *RESTRICTED_POINTER outim2) {
  __m256 vec_ire0 = vec<__m256>::load(ire + in_stride * 0);
  __m256 vec_ire1 = vec<__m256>::load(ire + in_stride * 1);
  __m256 vec_ire2 = vec<__m256>::load(ire + in_stride * 2);
  __m256 vec_ire3 = vec<__m256>::load(ire + in_stride * 3);
  __m256 vec_ire4 = vec<__m256>::load(ire + in_stride * 4);
  __m256 vec_ire5 = vec<__m256>::load(ire + in_stride * 5);
  __m256 vec_ire6 = vec<__m256>::load(ire + in_stride * 6);
  __m256 vec_ire7 = vec<__m256>::load(ire + in_stride * 7);

  __m256 vec_iim0 = vec<__m256>::load(iim + in_stride * 0);
  __m256 vec_iim1 = vec<__m256>::load(iim + in_stride * 1);
  __m256 vec_iim2 = vec<__m256>::load(iim + in_stride * 2);
  __m256 vec_iim3 = vec<__m256>::load(iim + in_stride * 3);
  __m256 vec_iim4 = vec<__m256>::load(iim + in_stride * 4);
  __m256 vec_iim5 = vec<__m256>::load(iim + in_stride * 5);
  __m256 vec_iim6 = vec<__m256>::load(iim + in_stride * 6);
  __m256 vec_iim7 = vec<__m256>::load(iim + in_stride * 7);

  __m256 t1re = vec_ire0 + vec_ire4;
  __m256 t2re = vec_ire1 + vec_ire5;
  __m256 t3re = vec_ire2 + vec_ire6;
  __m256 t4re = vec_ire3 + vec_ire7;
  __m256 t5re = vec_ire0 - vec_ire4;
  __m256 t6re = vec_ire1 - vec_ire5;
  __m256 t7re = vec_ire2 - vec_ire6;
  __m256 t8re = vec_ire3 - vec_ire7;
  __m256 t1im = vec_iim0 + vec_iim4;
  __m256 t2im = vec_iim1 + vec_iim5;
  __m256 t3im = vec_iim2 + vec_iim6;
  __m256 t4im = vec_iim3 + vec_iim7;
  __m256 t5im = vec_iim0 - vec_iim4;
  __m256 t6im = vec_iim1 - vec_iim5;
  __m256 t7im = vec_iim2 - vec_iim6;
  __m256 t8im = vec_iim3 - vec_iim7;
  __m256 q1re = t1re + t3re;
  __m256 q2re = t2re + t4re;
  __m256 q3re = t1re - t3re;
  __m256 q4re = t2re - t4re;
  __m256 q5re = t5re;
  __m256 q6re = (t6re + t8re) * vec<__m256>::set1(ONEOVER_SQRT2_FLOAT);
  __m256 q7re = t7re;
  __m256 q8re = (t6re - t8re) * vec<__m256>::set1(ONEOVER_SQRT2_FLOAT);
  __m256 q1im = t1im + t3im;
  __m256 q2im = t2im + t4im;
  __m256 q3im = t1im - t3im;
  __m256 q4im = t2im - t4im;
  __m256 q5im = t5im;
  __m256 q6im = (t6im + t8im) * vec<__m256>::set1(ONEOVER_SQRT2_FLOAT);
  __m256 q7im = t7im;
  __m256 q8im = (t6im - t8im) * vec<__m256>::set1(ONEOVER_SQRT2_FLOAT);
  __m256 s1re = q1re + q2re;
  __m256 s1im = q1im + q2im;
  __m256 s2re = q1re - q2re;
  __m256 s2im = q1im - q2im;
  __m256 s3re = q3re + q4im;
  __m256 s3im = q3im - q4re;
  __m256 s4re = q3re - q4im;
  __m256 s4im = q3im + q4re;
  __m256 s5re = q5re + q6im;
  __m256 s5im = q5im - q6re;
  __m256 s6re = q5re - q6im;
  __m256 s6im = q5im + q6re;
  __m256 s7re = q8re + q7im;
  __m256 s7im = q8im - q7re;
  __m256 s8re = q8re - q7im;
  __m256 s8im = q8im + q7re;

  __m256 ore0 = s1re;
  __m256 ore1 = s5re + s7re;
  __m256 ore2 = s3re;
  __m256 ore3 = s5re - s7re;
  __m256 ore4 = s2re;
  __m256 ore5 = s6re - s8re;
  __m256 ore6 = s4re;
  __m256 ore7 = s6re + s8re;
  __m256 oim0 = s1im;
  __m256 oim1 = s5im + s7im;
  __m256 oim2 = s3im;
  __m256 oim3 = s5im - s7im;
  __m256 oim4 = s2im;
  __m256 oim5 = s6im - s8im;
  __m256 oim6 = s4im;
  __m256 oim7 = s6im + s8im;
  copy_transpose8x8(out_stride, ore0, ore1, ore2, ore3, ore4, ore5, ore6, ore7,
                    outre1, outre2);
  copy_transpose8x8(out_stride, oim0, oim1, oim2, oim3, oim4, oim5, oim6, oim7,
                    outim1, outim2);
}

#ifdef __AVX512DQ__
static inline void avx512_oop_fwd_rad8_ps(
    const uint32_t in_stride, const uint32_t out_stride,
    const float *RESTRICTED_POINTER ire, const float *RESTRICTED_POINTER iim,
    float *RESTRICTED_POINTER outre1, float *RESTRICTED_POINTER outim1,
    float *RESTRICTED_POINTER outre2, float *RESTRICTED_POINTER outim2,
    float *RESTRICTED_POINTER outre3, float *RESTRICTED_POINTER outim3,
    float *RESTRICTED_POINTER outre4, float *RESTRICTED_POINTER outim4) {
  __m512 vec_ire0 = vec<__m512>::load(ire + in_stride * 0);
  __m512 vec_ire1 = vec<__m512>::load(ire + in_stride * 1);
  __m512 vec_ire2 = vec<__m512>::load(ire + in_stride * 2);
  __m512 vec_ire3 = vec<__m512>::load(ire + in_stride * 3);
  __m512 vec_ire4 = vec<__m512>::load(ire + in_stride * 4);
  __m512 vec_ire5 = vec<__m512>::load(ire + in_stride * 5);
  __m512 vec_ire6 = vec<__m512>::load(ire + in_stride * 6);
  __m512 vec_ire7 = vec<__m512>::load(ire + in_stride * 7);

  __m512 vec_iim0 = vec<__m512>::load(iim + in_stride * 0);
  __m512 vec_iim1 = vec<__m512>::load(iim + in_stride * 1);
  __m512 vec_iim2 = vec<__m512>::load(iim + in_stride * 2);
  __m512 vec_iim3 = vec<__m512>::load(iim + in_stride * 3);
  __m512 vec_iim4 = vec<__m512>::load(iim + in_stride * 4);
  __m512 vec_iim5 = vec<__m512>::load(iim + in_stride * 5);
  __m512 vec_iim6 = vec<__m512>::load(iim + in_stride * 6);
  __m512 vec_iim7 = vec<__m512>::load(iim + in_stride * 7);

  __m512 t1re = vec_ire0 + vec_ire4;
  __m512 t2re = vec_ire1 + vec_ire5;
  __m512 t3re = vec_ire2 + vec_ire6;
  __m512 t4re = vec_ire3 + vec_ire7;
  __m512 t5re = vec_ire0 - vec_ire4;
  __m512 t6re = vec_ire1 - vec_ire5;
  __m512 t7re = vec_ire2 - vec_ire6;
  __m512 t8re = vec_ire3 - vec_ire7;
  __m512 t1im = vec_iim0 + vec_iim4;
  __m512 t2im = vec_iim1 + vec_iim5;
  __m512 t3im = vec_iim2 + vec_iim6;
  __m512 t4im = vec_iim3 + vec_iim7;
  __m512 t5im = vec_iim0 - vec_iim4;
  __m512 t6im = vec_iim1 - vec_iim5;
  __m512 t7im = vec_iim2 - vec_iim6;
  __m512 t8im = vec_iim3 - vec_iim7;
  __m512 q1re = t1re + t3re;
  __m512 q2re = t2re + t4re;
  __m512 q3re = t1re - t3re;
  __m512 q4re = t2re - t4re;
  __m512 q5re = t5re;
  __m512 q6re = (t6re + t8re) * vec<__m512>::set1(ONEOVER_SQRT2_FLOAT);
  __m512 q7re = t7re;
  __m512 q8re = (t6re - t8re) * vec<__m512>::set1(ONEOVER_SQRT2_FLOAT);
  __m512 q1im = t1im + t3im;
  __m512 q2im = t2im + t4im;
  __m512 q3im = t1im - t3im;
  __m512 q4im = t2im - t4im;
  __m512 q5im = t5im;
  __m512 q6im = (t6im + t8im) * vec<__m512>::set1(ONEOVER_SQRT2_FLOAT);
  __m512 q7im = t7im;
  __m512 q8im = (t6im - t8im) * vec<__m512>::set1(ONEOVER_SQRT2_FLOAT);
  __m512 s1re = q1re + q2re;
  __m512 s1im = q1im + q2im;
  __m512 s2re = q1re - q2re;
  __m512 s2im = q1im - q2im;
  __m512 s3re = q3re + q4im;
  __m512 s3im = q3im - q4re;
  __m512 s4re = q3re - q4im;
  __m512 s4im = q3im + q4re;
  __m512 s5re = q5re + q6im;
  __m512 s5im = q5im - q6re;
  __m512 s6re = q5re - q6im;
  __m512 s6im = q5im + q6re;
  __m512 s7re = q8re + q7im;
  __m512 s7im = q8im - q7re;
  __m512 s8re = q8re - q7im;
  __m512 s8im = q8im + q7re;

  __m512 ore0 = s1re;
  __m512 ore1 = s5re + s7re;
  __m512 ore2 = s3re;
  __m512 ore3 = s5re - s7re;
  __m512 ore4 = s2re;
  __m512 ore5 = s6re - s8re;
  __m512 ore6 = s4re;
  __m512 ore7 = s6re + s8re;
  __m512 oim0 = s1im;
  __m512 oim1 = s5im + s7im;
  __m512 oim2 = s3im;
  __m512 oim3 = s5im - s7im;
  __m512 oim4 = s2im;
  __m512 oim5 = s6im - s8im;
  __m512 oim6 = s4im;
  __m512 oim7 = s6im + s8im;

  copy_transpose8x8(out_stride, _mm512_castps512_ps256(ore0),
                    _mm512_castps512_ps256(ore1), _mm512_castps512_ps256(ore2),
                    _mm512_castps512_ps256(ore3), _mm512_castps512_ps256(ore4),
                    _mm512_castps512_ps256(ore5), _mm512_castps512_ps256(ore6),
                    _mm512_castps512_ps256(ore7), outre1, outre2);
  copy_transpose8x8(
      out_stride, _mm512_extractf32x8_ps(ore0, 1),
      _mm512_extractf32x8_ps(ore1, 1), _mm512_extractf32x8_ps(ore2, 1),
      _mm512_extractf32x8_ps(ore3, 1), _mm512_extractf32x8_ps(ore4, 1),
      _mm512_extractf32x8_ps(ore5, 1), _mm512_extractf32x8_ps(ore6, 1),
      _mm512_extractf32x8_ps(ore7, 1), outre3, outre4);

  copy_transpose8x8(out_stride, _mm512_castps512_ps256(oim0),
                    _mm512_castps512_ps256(oim1), _mm512_castps512_ps256(oim2),
                    _mm512_castps512_ps256(oim3), _mm512_castps512_ps256(oim4),
                    _mm512_castps512_ps256(oim5), _mm512_castps512_ps256(oim6),
                    _mm512_castps512_ps256(oim7), outim1, outim2);
  copy_transpose8x8(
      out_stride, _mm512_extractf32x8_ps(oim0, 1),
      _mm512_extractf32x8_ps(oim1, 1), _mm512_extractf32x8_ps(oim2, 1),
      _mm512_extractf32x8_ps(oim3, 1), _mm512_extractf32x8_ps(oim4, 1),
      _mm512_extractf32x8_ps(oim5, 1), _mm512_extractf32x8_ps(oim6, 1),
      _mm512_extractf32x8_ps(oim7, 1), outim3, outim4);
}
#endif

void vec_ip_fwd_rad8_ps(const uint32_t num_columns,
                        const float *RESTRICTED_POINTER tre,
                        const float *RESTRICTED_POINTER tim,
                        float *RESTRICTED_POINTER ire,
                        float *RESTRICTED_POINTER iim) {
  size_t i = 0;
  while (i != num_columns) {
#ifdef __AVX512F__
    if ((num_columns - i) >= 16) {
      scale_ip_fwd_rad8_ps<__m512>(num_columns, tre + i, tim + i, ire + i,
                                   iim + i);
      i += 16;
      continue;
    }
#endif
#ifdef __ARM_NEON__
    if (num_columns > (1 << 11)) {
#endif
      if ((num_columns - i) >= 8) {
        scale_ip_fwd_rad8_ps<__m256>(num_columns, tre + i, tim + i, ire + i,
                                     iim + i);
        i += 8;
        continue;
      }
#ifdef __ARM_NEON__
    }
#endif
    if ((num_columns - i) >= 4) {
      scale_ip_fwd_rad8_ps<__m128>(num_columns, tre + i, tim + i, ire + i,
                                   iim + i);
      i += 4;
      continue;
    }
    fwd_scale_ip_rad8_ps(num_columns, tre + i, tim + i, ire + i, iim + i);
    i++;
  }
}

void vec_ip_fwd_rad4_ps(const uint32_t num_columns,
                        const float *RESTRICTED_POINTER tre,
                        const float *RESTRICTED_POINTER tim,
                        float *RESTRICTED_POINTER ire,
                        float *RESTRICTED_POINTER iim) {
  size_t i = 0;
#ifdef __AVX512F__
  bool enable_avx512 = num_columns > 32;
#endif
  while (i != num_columns) {
#ifdef __AVX512F__
    if (enable_avx512 && (num_columns - i) >= 16) {
      scale_ip_fwd_rad4_ps<__m512>(num_columns, tre + i, tim + i, ire + i,
                                   iim + i);
      i += 16;
      continue;
    }
#endif
    if ((num_columns - i) >= 8) {
      scale_ip_fwd_rad4_ps<__m256>(num_columns, tre + i, tim + i, ire + i,
                                   iim + i);
      i += 8;
      continue;
    }
    if ((num_columns - i) >= 4) {
      scale_ip_fwd_rad4_ps<__m128>(num_columns, tre + i, tim + i, ire + i,
                                   iim + i);
      i += 4;
      continue;
    }
    fwd_scale_ip_rad4_ps(num_columns, tre + i, tim + i, ire + i, iim + i);
    i++;
  }
}

// this will basically never be called because of the way radices are scheduled
void vec_oop_fwd_rad4_ps(const uint32_t stage, const fft_plan *p,
                         const float *RESTRICTED_POINTER ire,
                         const float *RESTRICTED_POINTER iim,
                         float *RESTRICTED_POINTER ore,
                         float *RESTRICTED_POINTER oim) {
  uint32_t num_total_iterations = p->iterations[stage];
  uint32_t in_stride = p->sizes[0] / 4;
  size_t i = 0;
  while (i != num_total_iterations) {
    size_t offset = p->tensor_permutation[i];
#ifndef __ARM_NEON__
    if ((num_total_iterations - i) >= 8) {
      size_t offset2 = p->tensor_permutation[i + 4];
      avx_oop_fwd_rad4_ps(in_stride, p->stride, ire + i, iim + i, ore + offset,
                          oim + offset, ore + offset2, oim + offset2);
      i += 8;
      continue;
    }
#endif
    if ((num_total_iterations - i) >= 4) {
      sse_oop_fwd_rad4_ps(in_stride, p->stride, ire + i, iim + i, ore + offset,
                          oim + offset);
      i += 4;
      continue;
    }
    fwd_oop_rad4_ps(in_stride, ire + i, iim + i, ore + offset, oim + offset);
    i++;
  }
}

void vec_oop_fwd_rad8_ps(const uint32_t stage, const fft_plan *p,
                         const float *RESTRICTED_POINTER ire,
                         const float *RESTRICTED_POINTER iim,
                         float *RESTRICTED_POINTER ore,
                         float *RESTRICTED_POINTER oim) {
  size_t i = 0;
  uint32_t num_iterations = p->iterations[stage];
  uint32_t in_stride = p->sizes[0] / 8;
#ifdef __AVX512DQ__
  bool enable_avx512 = in_stride > 256;  //
#endif
  while (i != num_iterations) {
    size_t offset = p->tensor_permutation[i];
#ifdef __AVX512DQ__
    if (enable_avx512 && (num_iterations - i) >= 16) {
      avx512_oop_fwd_rad8_ps(num_iterations, p->stride, ire + i, iim + i,
                             ore + offset, oim + offset,
                             ore + p->tensor_permutation[i + 4],
                             oim + p->tensor_permutation[i + 4],
                             ore + p->tensor_permutation[i + 8],
                             oim + p->tensor_permutation[i + 8],
                             ore + p->tensor_permutation[i + 12],
                             oim + p->tensor_permutation[i + 12]);
      i += 16;
      continue;
    }
#endif
    if ((num_iterations - i) >= 8) {
      size_t offset2 = p->tensor_permutation[i + 4];
      avx_oop_fwd_rad8_ps(in_stride, p->stride, ire + i, iim + i, ore + offset,
                          oim + offset, ore + offset2, oim + offset2);
      i += 8;
      continue;
    }
    if ((num_iterations - i) >= 4) {
      sse_oop_fwd_rad8_ps(in_stride, p->stride, ire + i, iim + i, ore + offset,
                          oim + offset);
      i += 4;
      continue;
    }
    fwd_oop_rad8_ps(in_stride, ire + i, iim + i, ore + offset, oim + offset);
    i++;
  }
}
