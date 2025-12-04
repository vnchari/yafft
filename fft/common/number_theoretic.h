//
// Created by Vivek Chari on 12/27/23.
//

#ifndef FFT_NUMBER_THEORETIC_H
#define FFT_NUMBER_THEORETIC_H

#include <algorithm>
#include <cstdint>
#include <cstring>
#include <tuple>
#include <vector>

#define CEILLOG2(X) \
  ((unsigned)(8 * sizeof(unsigned long long) - __builtin_clzll((X))))

uint64_t getfactor(uint64_t n);

void factorize(uint64_t n, uint32_t *m, size_t &i);

struct factorized_number {
  uint32_t N;
  uint32_t *factors;
  size_t n_factors = 0;
  explicit factorized_number(uint32_t n) {
    N = n;
    uint32_t tmp[CEILLOG2(n)];
    uint_fast64_t pow = 1;
    for (uint_fast64_t t = N; (t % 2) == 0; t /= 2) pow *= 2;
    if (pow != 1) tmp[n_factors++] = pow;
    factorize(n / pow, tmp, n_factors);
    factors = new uint32_t[n_factors];
    std::memcpy(factors, tmp, sizeof(N) * n_factors);
    std::sort(this->begin(), this->end());
  }
  [[nodiscard]] uint32_t *begin() const { return factors; }
  [[nodiscard]] uint32_t *end() const { return factors + n_factors; }
  uint32_t &operator[](size_t idx) const { return factors[idx]; }
};

template <class T>
T mulmod(T a, T b, T m) {
  if (m == 0) return a * b;
  T r = T();
  while (a > 0) {
    if (a & 1)
      if ((r += b) > m) r %= m;
    a >>= 1;
    if ((b <<= 1) > m) b %= m;
  }
  return r;
}

template <typename T>
T f(T x, T c, T mod) {
  return (mulmod(x, x, mod) + c) % mod;
}

bool miller_rabin_primality_test(uint64_t n, int iterations = 100);

uint32_t gen_primitive_root(uint32_t p);

uint32_t prime_mod_multi_inverse(uint32_t x, uint32_t prime);

int64_t composite_mod_multi_inverse(int64_t N, int64_t mod);

uint32_t* crt_mapping(uint32_t, uint32_t);

#endif  // FFT_NUMBER_THEORETIC_H
