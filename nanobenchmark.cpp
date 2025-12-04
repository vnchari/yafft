//
// Created by Vivek Chari on 12/25/23.
//
#define ANKERL_NANOBENCH_IMPLEMENT

#include <fftw3.h>
#include <ipp.h>
#include <malloc.h>

#include "fft/fft.h"
#include "other_implementations/nanobench.h"
static void flush() {
  const size_t bigger_than_cachesize = 4096 * 4096 * 8;
  volatile float *p = new float[bigger_than_cachesize];
  for (size_t i = 0; i < bigger_than_cachesize; i++) {
    p[i] = rand();
  }
  delete[] p;
  malloc_trim(0);
}

int main() {
  static const uint32_t N = 1 << 20;
  ankerl::nanobench::Bench b;
  b.title("FFT");
  b.performanceCounters(true);
  //  std::complex<float> arr[N];
  //  b.run("one",
  //        [&] { volatile auto inp = packed_complex_ps(N, arr); });
  //
  //  b.run("two",
  //        [&] { volatile auto inp = packed_complex_ps(N, arr); });
//  {
//    auto inp = packed_complex_ps(N);
//    auto out = packed_complex_ps(N);
//    fft_plan *p = generate_complex_plan(N);
//    b.run("Mine (size " + std::to_string(N) + ")",
//          [&] { fft_fwd_complex(p, inp, out); });
//    delete p;
//  }
//  {
//    auto inp = packed_complex_ps(N);
//    auto out = packed_complex_ps(N);
//    b.run("Mine (size " + std::to_string(N) + ")",
//          [&] { ankerl::nanobench::doNotOptimizeAway(memcpy(out.re, inp.re, sizeof (float) * inp.N));
//                        ankerl::nanobench::doNotOptimizeAway(memcpy(out.im, inp.im, sizeof (float) * inp.N));});
//  }
//  flush();
  {
    auto inp = packed_complex_ps(N);
    auto out = packed_complex_ps(N);
    fft_plan *p = generate_complex_plan(N);
    b.run("Mine (size " + std::to_string(N) + ")",
          [&] { fft_fwd_complex(p, inp, out); });
    delete p;
  }
  flush();
  {
    const int order = (int)(log((double)N) / log(2.0));
    IppsFFTSpec_C_32fc *pFFTSpec = nullptr;
    Ipp8u *pFFTSpecBuf, *pFFTInitBuf, *pFFTWorkBuf;
    Ipp32fc *pSrc = ippsMalloc_32fc(N);
    Ipp32fc *pDst = ippsMalloc_32fc(N);
    int sizeFFTSpec, sizeFFTInitBuf, sizeFFTWorkBuf;
    ippsFFTGetSize_C_32fc(order, IPP_NODIV_BY_ANY, ippAlgHintFast, &sizeFFTSpec,
                          &sizeFFTInitBuf, &sizeFFTWorkBuf);
    pFFTSpecBuf = ippsMalloc_8u(sizeFFTSpec);
    pFFTInitBuf = ippsMalloc_8u(sizeFFTInitBuf);
    pFFTWorkBuf = ippsMalloc_8u(sizeFFTWorkBuf);
    ippsFFTInit_C_32fc(&pFFTSpec, order, IPP_NODIV_BY_ANY, ippAlgHintFast,
                       pFFTSpecBuf, pFFTInitBuf);
    if (pFFTInitBuf) ippFree(pFFTInitBuf);
    b.run("Intel",
          [&] { ippsFFTFwd_CToC_32fc(pSrc, pDst, pFFTSpec, pFFTWorkBuf); });
    ippFree(pSrc);
    ippFree(pDst);
    if (pFFTWorkBuf) ippFree(pFFTWorkBuf);
    if (pFFTSpecBuf) ippFree(pFFTSpecBuf);
  }
  flush();
//  //  if (N < (1 << 20)){
//  //    fftwf_plan planf;
//  //    auto *in = (fftw_complex *)fftwf_malloc(sizeof(fftw_complex) * N);
//  //    auto *out = (fftw_complex *)fftwf_malloc(sizeof(fftw_complex) * N);
//  //    memset(in, 0, sizeof(fftw_complex) * N);
//  //    int flags = FFTW_MEASURE;
//  //    planf = fftwf_plan_dft_1d(N, (fftwf_complex *)in, (fftwf_complex
//  /*)out, /                              FFTW_FORWARD, flags); / b.run("FFTW
//  /(Measure)", [&] { fftwf_execute(planf); }); /    fftwf_destroy_plan(planf);
//  //    fftwf_free(in);
//  //    fftwf_free(out);
//  //    fftwf_cleanup();
//  //  }
    flush();
    {
      fftwf_plan planf;
      auto *in = (fftw_complex *)fftwf_malloc(sizeof(fftw_complex) * N);
      auto *out = (fftw_complex *)fftwf_malloc(sizeof(fftw_complex) * N);
      memset(in, 0, sizeof(fftw_complex) * N);
      int flags = FFTW_ESTIMATE | FFTW_PRESERVE_INPUT;
      planf = fftwf_plan_dft_1d(N, (fftwf_complex *)in, (fftwf_complex *)out,
                                FFTW_FORWARD, flags);
      b.run("FFTW (Estimate)", [&] { fftwf_execute(planf); });
      fftwf_destroy_plan(planf);
      fftwf_free(in);
      fftwf_free(out);
      fftwf_cleanup();
    }
    flush();
    b.run("max throughput", [&] {
        for(size_t i = 0; i < 20; i++)
          asm volatile("nop");
    });
}