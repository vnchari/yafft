//
// Created by Vivek Chari on 1/1/24.
//
#include "kernels.h"

void oop_rad2_ps(const uint32_t in_stride, const float *RESTRICTED_POINTER ire,
                 const float *RESTRICTED_POINTER iim,
                 float *RESTRICTED_POINTER ore, float *RESTRICTED_POINTER oim) {
  ore[0] = ire[0] + ire[in_stride];
  oim[0] = iim[0] + iim[in_stride];
  ore[1] = ire[0] - ire[in_stride];
  oim[1] = iim[0] - iim[in_stride];
}

void ip_rad2_ps(const uint32_t stride, float *RESTRICTED_POINTER ire,
                float *RESTRICTED_POINTER iim) {
  float tmp1 = ire[0 * stride];
  float tmp2 = iim[0 * stride];
  ire[0 * stride] = ire[0 * stride] + ire[stride * 1];
  ire[1 * stride] = tmp1 - ire[stride * 1];

  iim[0 * stride] = iim[0 * stride] + iim[stride];
  iim[1 * stride] = tmp2 - iim[stride];
}

void fwd_oop_rad4_ps(const uint32_t in_stride, const float *RESTRICTED_POINTER ire,
                     const float *RESTRICTED_POINTER iim,
                     float *RESTRICTED_POINTER ore,
                     float *RESTRICTED_POINTER oim) {
  float t1re = ire[in_stride * 0] + ire[in_stride * 2];
  float t1im = iim[in_stride * 0] + iim[in_stride * 2];
  float t3re = ire[in_stride * 0] - ire[in_stride * 2];
  float t3im = iim[in_stride * 0] - iim[in_stride * 2];

  float t2re = ire[in_stride * 1] + ire[in_stride * 3];
  float t2im = iim[in_stride * 1] + iim[in_stride * 3];
  float t4re = ire[in_stride * 1] - ire[in_stride * 3];
  float t4im = iim[in_stride * 1] - iim[in_stride * 3];
  ore[0] = t1re + t2re;
  oim[0] = t1im + t2im;

  ore[1] = t3re + t4im;
  oim[1] = t3im - t4re;

  ore[2] = t1re - t2re;
  oim[2] = t1im - t2im;

  ore[3] = t3re - t4im;
  oim[3] = t3im + t4re;
}

void fwd_ip_rad4_ps(const uint32_t stride, float *RESTRICTED_POINTER ire,
                    float *RESTRICTED_POINTER iim) {
  float t1re = ire[stride * 0] + ire[stride * 2];
  float t1im = iim[stride * 0] + iim[stride * 2];
  float t3re = ire[stride * 0] - ire[stride * 2];
  float t3im = iim[stride * 0] - iim[stride * 2];

  float t2re = ire[stride * 1] + ire[stride * 3];
  float t2im = iim[stride * 1] + iim[stride * 3];
  float t4re = ire[stride * 1] - ire[stride * 3];
  float t4im = iim[stride * 1] - iim[stride * 3];
  ire[stride * 0] = t1re + t2re;
  iim[stride * 0] = t1im + t2im;

  ire[stride * 1] = t3re + t4im;
  iim[stride * 1] = t3im - t4re;

  ire[stride * 2] = t1re - t2re;
  iim[stride * 2] = t1im - t2im;

  ire[stride * 3] = t3re - t4im;
  iim[stride * 3] = t3im + t4re;
}

void fwd_oop_rad8_ps(const uint32_t in_stride, const float *RESTRICTED_POINTER ire,
                     const float *RESTRICTED_POINTER iim,
                     float *RESTRICTED_POINTER ore,
                     float *RESTRICTED_POINTER oim) {
  float t1re = ire[in_stride * 0] + ire[in_stride * 4];
  float t2re = ire[in_stride * 1] + ire[in_stride * 5];
  float t3re = ire[in_stride * 2] + ire[in_stride * 6];
  float t4re = ire[in_stride * 3] + ire[in_stride * 7];
  float t5re = ire[in_stride * 0] - ire[in_stride * 4];
  float t6re = ire[in_stride * 1] - ire[in_stride * 5];
  float t7re = ire[in_stride * 2] - ire[in_stride * 6];
  float t8re = ire[in_stride * 3] - ire[in_stride * 7];
  float t1im = iim[in_stride * 0] + iim[in_stride * 4];
  float t2im = iim[in_stride * 1] + iim[in_stride * 5];
  float t3im = iim[in_stride * 2] + iim[in_stride * 6];
  float t4im = iim[in_stride * 3] + iim[in_stride * 7];
  float t5im = iim[in_stride * 0] - iim[in_stride * 4];
  float t6im = iim[in_stride * 1] - iim[in_stride * 5];
  float t7im = iim[in_stride * 2] - iim[in_stride * 6];
  float t8im = iim[in_stride * 3] - iim[in_stride * 7];
  float q1re = t1re + t3re;
  float q2re = t2re + t4re;
  float q3re = t1re - t3re;
  float q4re = t2re - t4re;
  float q5re = t5re;
  float q6re = (t6re + t8re) * ONEOVER_SQRT2_FLOAT;
  float q7re = t7re;
  float q8re = (t6re - t8re) * ONEOVER_SQRT2_FLOAT;
  float q1im = t1im + t3im;
  float q2im = t2im + t4im;
  float q3im = t1im - t3im;
  float q4im = t2im - t4im;
  float q5im = t5im;
  float q6im = (t6im + t8im) * ONEOVER_SQRT2_FLOAT;
  float q7im = t7im;
  float q8im = (t6im - t8im) * ONEOVER_SQRT2_FLOAT;
  float s1re = q1re + q2re;
  float s1im = q1im + q2im;
  float s2re = q1re - q2re;
  float s2im = q1im - q2im;
  float s3re = q3re + q4im;
  float s3im = q3im - q4re;
  float s4re = q3re - q4im;
  float s4im = q3im + q4re;
  float s5re = q5re + q6im;
  float s5im = q5im - q6re;
  float s6re = q5re - q6im;
  float s6im = q5im + q6re;
  float s7re = q8re + q7im;
  float s7im = q8im - q7re;
  float s8re = q8re - q7im;
  float s8im = q8im + q7re;
  ore[0] = s1re;
  ore[1] = s5re + s7re;
  ore[2] = s3re;
  ore[3] = s5re - s7re;
  ore[4] = s2re;
  ore[5] = s6re - s8re;
  ore[6] = s4re;
  ore[7] = s6re + s8re;
  oim[0] = s1im;
  oim[1] = s5im + s7im;
  oim[2] = s3im;
  oim[3] = s5im - s7im;
  oim[4] = s2im;
  oim[5] = s6im - s8im;
  oim[6] = s4im;
  oim[7] = s6im + s8im;
}

void fwd_ip_rad8_ps(const uint32_t stride, float *RESTRICTED_POINTER ire,
                    float *RESTRICTED_POINTER iim) {
  float t1re = ire[stride * 0] + ire[stride * 4];
  float t2re = ire[stride * 1] + ire[stride * 5];
  float t3re = ire[stride * 2] + ire[stride * 6];
  float t4re = ire[stride * 3] + ire[stride * 7];
  float t5re = ire[stride * 0] - ire[stride * 4];
  float t6re = ire[stride * 1] - ire[stride * 5];
  float t7re = ire[stride * 2] - ire[stride * 6];
  float t8re = ire[stride * 3] - ire[stride * 7];
  float t1im = iim[stride * 0] + iim[stride * 4];
  float t2im = iim[stride * 1] + iim[stride * 5];
  float t3im = iim[stride * 2] + iim[stride * 6];
  float t4im = iim[stride * 3] + iim[stride * 7];
  float t5im = iim[stride * 0] - iim[stride * 4];
  float t6im = iim[stride * 1] - iim[stride * 5];
  float t7im = iim[stride * 2] - iim[stride * 6];
  float t8im = iim[stride * 3] - iim[stride * 7];
  float q1re = t1re + t3re;
  float q2re = t2re + t4re;
  float q3re = t1re - t3re;
  float q4re = t2re - t4re;
  float q5re = t5re;
  float q6re = (t6re + t8re) * ONEOVER_SQRT2_FLOAT;
  float q7re = t7re;
  float q8re = (t6re - t8re) * ONEOVER_SQRT2_FLOAT;
  float q1im = t1im + t3im;
  float q2im = t2im + t4im;
  float q3im = t1im - t3im;
  float q4im = t2im - t4im;
  float q5im = t5im;
  float q6im = (t6im + t8im) * ONEOVER_SQRT2_FLOAT;
  float q7im = t7im;
  float q8im = (t6im - t8im) * ONEOVER_SQRT2_FLOAT;
  float s1re = q1re + q2re;
  float s1im = q1im + q2im;
  float s2re = q1re - q2re;
  float s2im = q1im - q2im;
  float s3re = q3re + q4im;
  float s3im = q3im - q4re;
  float s4re = q3re - q4im;
  float s4im = q3im + q4re;
  float s5re = q5re + q6im;
  float s5im = q5im - q6re;
  float s6re = q5re - q6im;
  float s6im = q5im + q6re;
  float s7re = q8re + q7im;
  float s7im = q8im - q7re;
  float s8re = q8re - q7im;
  float s8im = q8im + q7re;
  ire[stride * 0] = s1re;
  ire[stride * 1] = s5re + s7re;
  ire[stride * 2] = s3re;
  ire[stride * 3] = s5re - s7re;
  ire[stride * 4] = s2re;
  ire[stride * 5] = s6re - s8re;
  ire[stride * 6] = s4re;
  ire[stride * 7] = s6re + s8re;
  iim[stride * 0] = s1im;
  iim[stride * 1] = s5im + s7im;
  iim[stride * 2] = s3im;
  iim[stride * 3] = s5im - s7im;
  iim[stride * 4] = s2im;
  iim[stride * 5] = s6im - s8im;
  iim[stride * 6] = s4im;
  iim[stride * 7] = s6im + s8im;
}

void fwd_scale_ip_rad8_ps(const uint32_t stride, const float *RESTRICTED_POINTER tre,
                          const float *RESTRICTED_POINTER tim,
                          float *RESTRICTED_POINTER ire,
                          float *RESTRICTED_POINTER iim) {
  float scaled_i0re = complex_multiply_re(ire[stride * 0], iim[stride * 0],
                                          tre[stride * 0], tim[stride * 0]);
  float scaled_i1re = complex_multiply_re(ire[stride * 1], iim[stride * 1],
                                          tre[stride * 1], tim[stride * 1]);
  float scaled_i2re = complex_multiply_re(ire[stride * 2], iim[stride * 2],
                                          tre[stride * 2], tim[stride * 2]);
  float scaled_i3re = complex_multiply_re(ire[stride * 3], iim[stride * 3],
                                          tre[stride * 3], tim[stride * 3]);
  float scaled_i4re = complex_multiply_re(ire[stride * 4], iim[stride * 4],
                                          tre[stride * 4], tim[stride * 4]);
  float scaled_i5re = complex_multiply_re(ire[stride * 5], iim[stride * 5],
                                          tre[stride * 5], tim[stride * 5]);
  float scaled_i6re = complex_multiply_re(ire[stride * 6], iim[stride * 6],
                                          tre[stride * 6], tim[stride * 6]);
  float scaled_i7re = complex_multiply_re(ire[stride * 7], iim[stride * 7],
                                          tre[stride * 7], tim[stride * 7]);

  float scaled_i0im = complex_multiply_im(ire[stride * 0], iim[stride * 0],
                                          tre[stride * 0], tim[stride * 0]);
  float scaled_i1im = complex_multiply_im(ire[stride * 1], iim[stride * 1],
                                          tre[stride * 1], tim[stride * 1]);
  float scaled_i2im = complex_multiply_im(ire[stride * 2], iim[stride * 2],
                                          tre[stride * 2], tim[stride * 2]);
  float scaled_i3im = complex_multiply_im(ire[stride * 3], iim[stride * 3],
                                          tre[stride * 3], tim[stride * 3]);
  float scaled_i4im = complex_multiply_im(ire[stride * 4], iim[stride * 4],
                                          tre[stride * 4], tim[stride * 4]);
  float scaled_i5im = complex_multiply_im(ire[stride * 5], iim[stride * 5],
                                          tre[stride * 5], tim[stride * 5]);
  float scaled_i6im = complex_multiply_im(ire[stride * 6], iim[stride * 6],
                                          tre[stride * 6], tim[stride * 6]);
  float scaled_i7im = complex_multiply_im(ire[stride * 7], iim[stride * 7],
                                          tre[stride * 7], tim[stride * 7]);

  float t1re = scaled_i0re + scaled_i4re;
  float t2re = scaled_i1re + scaled_i5re;
  float t3re = scaled_i2re + scaled_i6re;
  float t4re = scaled_i3re + scaled_i7re;
  float t5re = scaled_i0re - scaled_i4re;
  float t6re = scaled_i1re - scaled_i5re;
  float t7re = scaled_i2re - scaled_i6re;
  float t8re = scaled_i3re - scaled_i7re;
  float t1im = scaled_i0im + scaled_i4im;
  float t2im = scaled_i1im + scaled_i5im;
  float t3im = scaled_i2im + scaled_i6im;
  float t4im = scaled_i3im + scaled_i7im;
  float t5im = scaled_i0im - scaled_i4im;
  float t6im = scaled_i1im - scaled_i5im;
  float t7im = scaled_i2im - scaled_i6im;
  float t8im = scaled_i3im - scaled_i7im;
  float q1re = t1re + t3re;
  float q2re = t2re + t4re;
  float q3re = t1re - t3re;
  float q4re = t2re - t4re;
  float q5re = t5re;
  float q6re = (t6re + t8re) * ONEOVER_SQRT2_FLOAT;
  float q7re = t7re;
  float q8re = (t6re - t8re) * ONEOVER_SQRT2_FLOAT;
  float q1im = t1im + t3im;
  float q2im = t2im + t4im;
  float q3im = t1im - t3im;
  float q4im = t2im - t4im;
  float q5im = t5im;
  float q6im = (t6im + t8im) * ONEOVER_SQRT2_FLOAT;
  float q7im = t7im;
  float q8im = (t6im - t8im) * ONEOVER_SQRT2_FLOAT;
  ire[stride * 0] = q1re + q2re;
  float s1im = q1im + q2im;
  iim[stride * 0] = s1im;
  float s2re = q1re - q2re;
  ire[stride * 4] = s2re;
  float s2im = q1im - q2im;
  iim[stride * 4] = s2im;
  float s3re = q3re + q4im;
  ire[stride * 2] = s3re;
  float s3im = q3im - q4re;
  iim[stride * 2] = s3im;
  float s4re = q3re - q4im;
  ire[stride * 6] = s4re;
  float s4im = q3im + q4re;
  iim[stride * 6] = s4im;
  float s5re = q5re + q6im;
  float s7re = q8re + q7im;
  ire[stride * 1] = s5re + s7re;
  ire[stride * 3] = s5re - s7re;
  float s5im = q5im - q6re;
  float s7im = q8im - q7re;
  iim[stride * 1] = s5im + s7im;
  iim[stride * 3] = s5im - s7im;
  float s6re = q5re - q6im;
  float s8re = q8re - q7im;
  ire[stride * 5] = s6re - s8re;
  ire[stride * 7] = s6re + s8re;
  float s6im = q5im + q6re;
  float s8im = q8im + q7re;
  iim[stride * 5] = s6im - s8im;
  iim[stride * 7] = s6im + s8im;
}

void fwd_scale_ip_rad4_ps(const uint32_t stride, const float *RESTRICTED_POINTER tre,
                          const float *RESTRICTED_POINTER tim,
                          float *RESTRICTED_POINTER ire,
                          float *RESTRICTED_POINTER iim) {
  float scaled_i0re = complex_multiply_re(ire[stride * 0], iim[stride * 0],
                                          tre[stride * 0], tim[stride * 0]);
  float scaled_i1re = complex_multiply_re(ire[stride * 1], iim[stride * 1],
                                          tre[stride * 1], tim[stride * 1]);
  float scaled_i2re = complex_multiply_re(ire[stride * 2], iim[stride * 2],
                                          tre[stride * 2], tim[stride * 2]);
  float scaled_i3re = complex_multiply_re(ire[stride * 3], iim[stride * 3],
                                          tre[stride * 3], tim[stride * 3]);

  float scaled_i0im = complex_multiply_im(ire[stride * 0], iim[stride * 0],
                                          tre[stride * 0], tim[stride * 0]);
  float scaled_i1im = complex_multiply_im(ire[stride * 1], iim[stride * 1],
                                          tre[stride * 1], tim[stride * 1]);
  float scaled_i2im = complex_multiply_im(ire[stride * 2], iim[stride * 2],
                                          tre[stride * 2], tim[stride * 2]);
  float scaled_i3im = complex_multiply_im(ire[stride * 3], iim[stride * 3],
                                          tre[stride * 3], tim[stride * 3]);

  float t1re = scaled_i0re + scaled_i2re;
  float t1im = scaled_i0im + scaled_i2im;
  float t3re = scaled_i0re - scaled_i2re;
  float t3im = scaled_i0im - scaled_i2im;

  float t2re = scaled_i1re + scaled_i3re;
  float t2im = scaled_i1im + scaled_i3im;
  float t4re = scaled_i1re - scaled_i3re;
  float t4im = scaled_i1im - scaled_i3im;
  ire[stride * 0] = t1re + t2re;
  iim[stride * 0] = t1im + t2im;

  ire[stride * 1] = t3re + t4im;
  iim[stride * 1] = t3im - t4re;

  ire[stride * 2] = t1re - t2re;
  iim[stride * 2] = t1im - t2im;

  ire[stride * 3] = t3re - t4im;
  iim[stride * 3] = t3im + t4re;
}
