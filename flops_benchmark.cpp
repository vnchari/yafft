//
// Created by Vivek Chari on 12/25/23.
//

#include <fftw3.h>
#include <ipp.h>
#include <vector>
#include "fft/fft.h"
#include "other_implementations/VariadicTable.h"
#include "other_implementations/pffft.h"
#if defined(HAVE_SYS_TIMES)
inline double uclock_sec(void) {
  static double ttclk = 0.;
  if (ttclk == 0.) ttclk = sysconf(_SC_CLK_TCK);
  struct tms t;
  return ((double)times(&t)) / ttclk;
}
#else
double uclock_sec() { return (double) __rdtsc(); }
#endif

int main() {
  const int iteration_scaler = 5120000 * 2;
  double flops, gflops;
  const int n_test_points = 18;
  int test_sizes[n_test_points];
  for (int i = 0; i < n_test_points; i++) test_sizes[i] = (1 << (i + 5));
  std::vector<double> complex_pffft;
  std::vector<double> complex_fftw3;
  std::vector<double> complex_yafft;
  std::vector<double> complex_eigen;
  std::vector<double> complex_ipp;

  std::vector<double> real_pffft;
  std::vector<double> real_fftw3;
  std::vector<double> real_yafft;
  std::vector<double> real_eigen;
  std::vector<double> real_ipp;
  for (auto N : test_sizes) {
    int max_iter = iteration_scaler / N * 4;
    const int order = (int)(log((double)N) / log(2.0));
    IppsFFTSpec_R_32f *pFFTSpec = nullptr;
    Ipp8u *pFFTSpecBuf, *pFFTInitBuf, *pFFTWorkBuf;
    Ipp32f *pSrc = ippsMalloc_32f(N);
    Ipp32f *pDst = ippsMalloc_32f(N);
    int sizeFFTSpec, sizeFFTInitBuf, sizeFFTWorkBuf;
    ippsFFTGetSize_R_32f(order, IPP_FFT_NODIV_BY_ANY, ippAlgHintFast,
                         &sizeFFTSpec, &sizeFFTInitBuf, &sizeFFTWorkBuf);
    pFFTSpecBuf = ippsMalloc_8u(sizeFFTSpec);
    pFFTInitBuf = ippsMalloc_8u(sizeFFTInitBuf);
    pFFTWorkBuf = ippsMalloc_8u(sizeFFTWorkBuf);

    ippsFFTInit_R_32f(&pFFTSpec, order, IPP_FFT_NODIV_BY_ANY,
                      ippAlgHintFast, pFFTSpecBuf, pFFTInitBuf);
    auto t0 = __rdtsc();
    for (int iter = 0; iter < max_iter; ++iter)
      ippsFFTFwd_RToCCS_32f(pSrc, pDst, pFFTSpec, pFFTWorkBuf);
    auto t1 = __rdtsc();
    auto elapsed = (t1 - t0) / CLOCKS_PER_SEC;
    flops = (max_iter) * ((2.5) * N * log((double)N) / M_LN2);
    gflops = flops / 1e9 / elapsed;
    if (pFFTWorkBuf) ippFree(pFFTWorkBuf);
    if (pFFTSpecBuf) ippFree(pFFTSpecBuf);
    ippFree(pSrc);
    ippFree(pDst);
    real_ipp.push_back(gflops);
  }
  for (auto N : test_sizes) {
    int max_iter = iteration_scaler / N * 4;
    const int order = (int)(log((double)N) / log(2.0));
    IppsFFTSpec_C_32fc *pFFTSpec = nullptr;
    Ipp8u *pFFTSpecBuf, *pFFTInitBuf, *pFFTWorkBuf;
    Ipp32fc *pSrc = ippsMalloc_32fc(N);
    Ipp32fc *pDst = ippsMalloc_32fc(N);
    int sizeFFTSpec, sizeFFTInitBuf, sizeFFTWorkBuf;
    ippsFFTGetSize_C_32fc(order, IPP_FFT_NODIV_BY_ANY, ippAlgHintAccurate,
                          &sizeFFTSpec, &sizeFFTInitBuf, &sizeFFTWorkBuf);
    pFFTSpecBuf = ippsMalloc_8u(sizeFFTSpec);
    pFFTInitBuf = ippsMalloc_8u(sizeFFTInitBuf);
    pFFTWorkBuf = ippsMalloc_8u(sizeFFTWorkBuf);

    ippsFFTInit_C_32fc(&pFFTSpec, order, IPP_FFT_NODIV_BY_ANY,
                       ippAlgHintAccurate, pFFTSpecBuf, pFFTInitBuf);
    auto t0 = __rdtsc();
    for (int iter = 0; iter < max_iter; ++iter)
      ippsFFTFwd_CToC_32fc(pSrc, pDst, pFFTSpec, pFFTWorkBuf);
    auto t1 = __rdtsc();
    auto elapsed = ((double) (t1 - t0) + 1e-16) / CLOCKS_PER_SEC;
    flops = (max_iter) * ((5) * N * log((double)N) / M_LN2);
    gflops = flops / 1e9 / elapsed;
    if (pFFTWorkBuf) ippFree(pFFTWorkBuf);
    if (pFFTSpecBuf) ippFree(pFFTSpecBuf);
    ippFree(pSrc);
    ippFree(pDst);
    complex_ipp.push_back(gflops);
  }
  for (auto N : test_sizes) {
    int max_iter = iteration_scaler / N * 4;
    auto inp = packed_complex_ps(N);
    auto out = packed_complex_ps(N);
    fft_plan *p = generate_complex_plan(N);
    fft_fwd_complex(p, inp, out);
    auto t0 = __rdtsc();
    for (int j = 0; j < max_iter; ++j) fft_fwd_complex(p, inp, out);
    auto t1 = __rdtsc();
    auto elapsed = ((double) (t1 - t0) + 1e-16) / CLOCKS_PER_SEC;
    flops = (max_iter) * ((2.5) * N * log((double)N) / M_LN2);
    gflops = flops / 1e9 / elapsed;
    delete p;
    complex_yafft.push_back(gflops);
  }
  for (auto N : test_sizes) {
    int max_iter = iteration_scaler / N * 4;
    auto inp = packed_real_ps(N);
    auto out = packed_complex_ps(N);
    real_plan *p = generate_real_plan(N);
    fft_fwd_real(p, inp, out);
    auto t0 = __rdtsc();
    for (int j = 0; j < max_iter; ++j) fft_fwd_real(p, inp, out);
    auto t1 = __rdtsc();
    auto elapsed = ((double) (t1 - t0) + 1e-16) / CLOCKS_PER_SEC;
    flops = (max_iter) * ((2.5) * N * log((double)N) / M_LN2);
    gflops = flops / 1e9 / elapsed;
    delete p;
    real_yafft.push_back(gflops);
  }
    for (auto N : test_sizes) {
      int max_iter = iteration_scaler / N * 4;
      fftwf_plan planf;
      auto *in = (fftw_complex *)fftwf_malloc(sizeof(fftw_complex) * N);
      auto *out = (fftw_complex *)fftwf_malloc(sizeof(fftw_complex) * N);
      memset(in, 0, sizeof(fftw_complex) * N);
      int flags = FFTW_ESTIMATE;
      planf = fftwf_plan_dft_1d(N, (fftwf_complex *)in, (fftwf_complex *)out,
                                FFTW_FORWARD, flags);
      t0 = uclock_sec();
      for (int iter = 0; iter < max_iter; ++iter) fftwf_execute(planf);
      t1 = uclock_sec();

      fftwf_destroy_plan(planf);
      fftwf_free(in);
      fftwf_free(out);

      flops = (max_iter) * ((5) * N * log((double)N) / M_LN2);
      gflops = flops / 1e9 / (t1 - t0 + 1e-16);
      complex_fftw3.push_back(gflops);
    }
    for (auto N : test_sizes) {
      int max_iter = iteration_scaler / N * 4;
      fftwf_plan planf;
      auto *in = (fftw_complex *)fftwf_malloc(sizeof(fftw_complex) * N);
      auto *out = (fftw_complex *)fftwf_malloc(sizeof(fftw_complex) * N);
      memset(in, 0, sizeof(fftw_complex) * N);
      int flags = FFTW_ESTIMATE;
      planf = fftwf_plan_dft_r2c_1d(N, (float *)in, (fftwf_complex *)out,
      flags); t0 = uclock_sec(); for (int iter = 0; iter < max_iter; ++iter)
      fftwf_execute(planf); t1 = uclock_sec(); fftwf_destroy_plan(planf);
      fftwf_free(in);
      fftwf_free(out);
      flops = (max_iter) * ((2.5) * N * log((double)N) / M_LN2);
      gflops = flops / 1e9 / (t1 - t0 + 1e-16);
      real_fftw3.push_back(gflops);
    }

    for (auto N : test_sizes) {
      int max_iter = iteration_scaler / N * 4;
      int Nfloat = N * 2;
      int Nbytes = Nfloat * sizeof(float);
      auto *X = (float *)pffft_aligned_malloc(Nbytes),
           *Y = (float *)pffft_aligned_malloc(Nbytes),
           *Z = (float *)pffft_aligned_malloc(Nbytes);
      PFFFT_Setup *s = pffft_new_setup(N, PFFFT_COMPLEX);
      t0 = uclock_sec();
      for (int j = 0; j < max_iter; ++j) {
        pffft_transform(s, X, Z, Y, PFFFT_FORWARD);
        pffft_zreorder(s, X, Z, PFFFT_FORWARD);
      }
      t1 = uclock_sec();
      flops = (max_iter) * ((5) * N * log((double)N) / M_LN2);
      gflops = flops / 1e9 / (t1 - t0 + 1e-16) / CLOCKS_PER_SEC;
      complex_pffft.push_back(gflops);
      pffft_aligned_free(X);
      pffft_aligned_free(Y);
      pffft_aligned_free(Z);
    }
    for (auto N : test_sizes) {
      int max_iter = iteration_scaler / N * 4;
      int Nfloat = N;
      int Nbytes = Nfloat * sizeof(float);
      auto *X = (float *)pffft_aligned_malloc(Nbytes),
           *Y = (float *)pffft_aligned_malloc(Nbytes),
           *Z = (float *)pffft_aligned_malloc(Nbytes);
      PFFFT_Setup *s = pffft_new_setup(N, PFFFT_REAL);
      t0 = uclock_sec();
      for (int j = 0; j < max_iter; ++j) {
        pffft_transform(s, X, Z, Y, PFFFT_FORWARD);
        pffft_zreorder(s, X, Z, PFFFT_FORWARD);
      }
      t1 = uclock_sec();
      flops = (max_iter) * ((2.5) * N * log((double)N) / M_LN2);
      gflops = flops / 1e9 / (t1 - t0 + 1e-16);
      real_pffft.push_back(gflops);
    }
    for (auto N : test_sizes) {
      Eigen::FFT<float> fft;
      int max_iter = iteration_scaler / N * 4;
      Eigen::VectorX<std::complex<float>> input =
          Eigen::VectorX<std::complex<float>>::Random(N);
      Eigen::VectorX<std::complex<float>> output =
          Eigen::VectorX<std::complex<float>>::Random(N);
      t0 = uclock_sec();
      for (int iter = 0; iter < max_iter; ++iter) fft.fwd(output, input);
      t1 = uclock_sec();
      flops = (max_iter) * ((5) * N * log((double)N) / M_LN2);
      gflops = flops / 1e9 / (t1 - t0 + 1e-16);
      complex_eigen.push_back(gflops);
    }
    for (auto N : test_sizes) {
      Eigen::FFT<float> fft;
      int max_iter = iteration_scaler / N * 4;
      Eigen::VectorX<float> input = Eigen::VectorX<float>::Random(N);
      Eigen::VectorX<std::complex<float>> output =
          Eigen::VectorX<std::complex<float>>::Random(N);
      t0 = uclock_sec();
      for (int iter = 0; iter < max_iter; ++iter) fft.fwd(output, input);
      t1 = uclock_sec();
      flops = (max_iter) * ((5) * N * log((double)N) / M_LN2);
      gflops = flops / 1e9 / (t1 - t0 + 1e-16);
      real_eigen.push_back(gflops);
    }

  VariadicTable<int, double, double, double, double> vt(
      {"Size",
       //          "Eigen (Complex)", "Eigen (Real)",
       //          "PFFFT (Complex)", "PFFFT (Real)",
       "IPP (Complex)", "IPP (Real)",
       //       "FFTW3 (Complex)", "FFTW3 (Real)",
       "YAFFT (Complex)", "YAFFT (Real)"},
      10);
  std::cout << "Performance in GFLOPS" << std::fixed << std::setprecision(1)
            << '\n';
  for (uint32_t i = 0; i < n_test_points; i++) {
    vt.addRow(test_sizes[i],
              //              complex_eigen.at(i), real_eigen.at(i),
              //              complex_pffft.at(i), real_pffft.at(i),
              complex_ipp.at(i), real_ipp.at(i), complex_yafft.at(i),
              real_yafft.at(i)

              //              complex_fftw3.at(i),real_fftw3.at(i)
    );
  }
  vt.print(std::cout);
  return 0;
}
