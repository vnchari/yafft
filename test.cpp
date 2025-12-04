//
// Created by Vivek Chari on 1/1/24.
//

#include <eigen3/unsupported/Eigen/FFT>
//#include <unsupported/Eigen/FFT>
#include <iostream>

#include "fft/fft.h"

int main() {
  uint32_t N = 1 << 21;
  Eigen::VectorX<std::complex<float>> input = Eigen::VectorXcf::Random(N);
  Eigen::VectorX<std::complex<float>> eigen_output(N);
  Eigen::VectorX<std::complex<float>> kffft_output(N);
  Eigen::FFT<float> eigenfft;
  packed_complex_ps kffft_input = packed_complex_ps(N, input.data());
  packed_complex_ps kffft_output_ = packed_complex_ps(N);

  eigenfft.inv(eigen_output, input);
  std::cout << "done eigen" << std::endl;

  fft_plan *p = generate_complex_plan(N);
//  fft_fwd_complex(p, kffft_input, kffft_output_);
  fft_inv_complex(p, kffft_input, kffft_output_);
  kffft_output_.unpack_to(kffft_output.data());
  float diff = (kffft_output - eigen_output).norm() / eigen_output.norm();
  std::cout << "size " << N << " diff=" << diff << "" << std::endl;
  delete p;
  return 0;
}

//int main() {
//  uint32_t N = 1024;
//  Eigen::VectorX<float> input = Eigen::VectorXf::Random(N);
//  Eigen::VectorX<std::complex<float>> eigen_output(N);
//  Eigen::VectorX<std::complex<float>> kffft_output(N);
//  Eigen::FFT<float> eigenfft;
//  packed_real_ps kffft_input = packed_real_ps(N, input.data());
//  packed_complex_ps kffft_output_ = packed_complex_ps(N);
//
//  eigenfft.fwd(eigen_output, input);
//  std::cout << "done eigen" << std::endl;
//
//  real_plan *p = generate_real_plan(N);
//  //  fft_fwd_complex(p, kffft_input, kffft_output_);
//  fft_fwd_real(p, kffft_input, kffft_output_);
//  kffft_output_.unpack_to(kffft_output.data());
//  float diff = (kffft_output - eigen_output).norm() / eigen_output.norm();
//  std::cout << "size " << N << " diff=" << diff << "" << std::endl;
//  delete p;
//
//  return 0;
//}
//
//int main() {
//  uint32_t N = 32;
//  Eigen::VectorX<float> input = Eigen::VectorXf::Random(N);
//  Eigen::VectorX<float> actual(N);
//  packed_real_ps kffft_input = packed_real_ps(N, input.data());
//  packed_complex_ps kffft_output_ = packed_complex_ps(N);
//
//  real_plan *p = generate_real_plan(N);
//  fft_fwd_real(p, kffft_input, kffft_output_);
//  fft_inv_real(p, kffft_output_, kffft_input);
//  kffft_input.unpack_to(actual.data());
//
//  float diff = (actual - input).norm() / actual.norm();
//  for(auto i : actual)
//    std::cout << i << ",";
//  std::cout << "\n";
//
//
//  for(auto i : input)
//    std::cout << i << ",";
//  std::cout << "\n";
//
//
//  for(uint32_t i = 0; i < N /2; i++)
//    std::cout << kffft_input.im[i] << ",";
//  std::cout << "\n";
//
//
//  std::cout << "size " << N << " diff=" << diff << "" << std::endl;
//  delete p;
//  return 0;
//}

//int main() {
//  uint32_t N = 32;
//  Eigen::FFT<float> eigenfft;
//
//  Eigen::VectorX<std::complex<float>> input(N);
//  Eigen::VectorX<float> tmp = Eigen::VectorXf::Random(N);
//  eigenfft.fwd(input, tmp);
//  Eigen::VectorX<float> eigen_output(N);
//  Eigen::VectorX<std::complex<float>> kffft_output(N);
//  packed_complex_ps kffft_input = packed_complex_ps(N);
//  packed_complex_ps kffft_output_ = packed_complex_ps(N);
//  fft_plan *p = generate_complex_plan(N);
//  fft_fwd_complex(p, kffft_input, kffft_output_);
//  kffft_output_.unpack_to(kffft_output.data());
//  delete p;
//  return 0;
//}
