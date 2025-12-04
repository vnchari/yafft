//
// Created by Vivek Chari on 12/27/23.
//

#include "number_theoretic.h"

static inline uint32_t internal_powmod(uint32_t a, uint32_t b,
                                            uint32_t p) {
  uint32_t res = 1;
  while (b)
    if (b & 1)
      res = uint32_t(res * 1ll * a % p), --b;
    else
      a = uint32_t(a * 1ll * a % p), b >>= 1;
  return res;
}

uint32_t gen_primitive_root(uint32_t p) {
  std::vector<uint32_t> fact;
  fact.reserve(25);
  uint32_t phi = p - 1, n = phi;
  for (uint32_t i = 2; i * i <= n; ++i)
    if (n % i == 0) {
      fact.push_back(i);
      while (n % i == 0) n /= i;
    }
  if (n > 1) fact.push_back(n);
  for (uint32_t res = 2; res <= p; ++res) {
    bool real_prim_root = true;
    for (uint32_t i = 0; i < fact.size() && real_prim_root; ++i)
      real_prim_root &= internal_powmod(res, phi / fact[i], p) != 1;
    if (real_prim_root) return res;
  }
  return -1;
}

uint32_t prime_mod_multi_inverse(uint32_t x, uint32_t prime) {
  return internal_powmod(x, prime - 2, prime);
}

// execute a multiplication modulo
static inline uint_fast64_t native_multiplication_modulo(
    uint_fast64_t a, uint_fast64_t b, const uint_fast64_t mod) {
  uint_fast64_t res = 0, tmp;
  for (b %= mod; a; a& 1 ? b >= mod - res ? res -= mod : 0, res += b : 0,
                    a >>= 1, (tmp = b) >= mod - b ? tmp -= mod : 0, b += tmp)
    ;
  return res % mod;
}

static inline uint_fast64_t integer_square_root(uint_fast64_t n) {
  uint_fast64_t a = 0, b, c;
  for (b = 1ULL << 62; b;
       c = a + b, n -= c &= -(n >= c), a = (a >> 1) | (c & b), b >>= 2)
    ;
  return a;
}

bool miller_rabin_primality_test(const uint_fast64_t n, int iterations) {
  uint_fast64_t a = 0, b, c, d, e, f;
  int h, i;
  if ((n == 1) == (n & 1)) return n == 2;
  for (b = c = n - 1, h = 0; !(b & 1); b >>= 1, ++h)
    ;
  for (; iterations--;) {
    for (uint32_t g = 0; g < sizeof(a); ((char*)&a)[g++] = (char)rand())
      ;  // random number.
    do
      for (d = e = 1 + a % c, f = n; (d %= f) && (f %= d);)
        ;
    while (d > 1 && f > 1);
    for (d = f = 1; f <= b; f <<= 1)
      ;
    for (; f >>= 1; d = native_multiplication_modulo(d, d, n),
                    f & b && (d = native_multiplication_modulo(e, d, n)))
      ;
    if (d == 1) continue;
    for (i = h; i-- && d != c; d = native_multiplication_modulo(d, d, n))
      ;
    if (d != c) return false;
  }
  return true;
}

// factorizer function
uint_fast64_t factorize_rho(const uint_fast64_t n, uint32_t limit) {
  uint32_t a = -1, b = 2;
  limit = 1 << limit;
  uint_fast64_t c, d = 1 + rand(), e, f = 0;
  c = d %= n;
  do {
    if (++a == b) {
      if (a == limit) break;
      d = c, b <<= 1, a = 0;
    }
    c = native_multiplication_modulo(c, c, n);
    for (++c, c *= c != n, e = n, f = c > d ? c - d : d - c;
         (f %= e) && (e %= f);)
      ;
  } while ((f |= e) == 1);
  return f;
}

// factorization manager
uint_fast64_t getfactor(const uint_fast64_t n) {
  static const uint_fast64_t list[26] = {2,  3,  5,  7,  11, 13, 17, 19, 23,
                                         29, 31, 37, 41, 43, 47, 53, 59, 61,
                                         67, 71, 73, 79, 83, 89, 97, 1};
  uint_fast64_t res;
  switch (n) {
    case 0:
    case 1:
    case 2:
    case 3:
      res = n;
      break;
    default:
      uint32_t q;
      for (q = 0; q < 25 && n % list[q]; ++q)
        ;
      res = list[q];
      if (res == 1 && !miller_rabin_primality_test(n, 20)) {
        res = integer_square_root(n);
        if (res * res != n)
          for (uint32_t i = 10; res = factorize_rho(n, ++i), res == 1;)
            ;
      }
  }
  return res;
}

inline int_fast64_t internal_gcd(int_fast64_t a, int_fast64_t b,
                                 int_fast64_t& x, int_fast64_t& y) {
  x = 1, y = 0;
  int_fast64_t x1 = 0, y1 = 1, a1 = a, b1 = b;
  while (b1) {
    int_fast64_t q = a1 / b1;
    std::tie(x, x1) = std::make_tuple(x1, x - q * x1);
    std::tie(y, y1) = std::make_tuple(y1, y - q * y1);
    std::tie(a1, b1) = std::make_tuple(b1, a1 - q * b1);
  }
  return a1;
}

int_fast64_t composite_mod_multi_inverse(int_fast64_t N, int_fast64_t mod) {
  int_fast64_t x, y;
  int_fast64_t g = internal_gcd(N, mod, x, y);
  if (g != 1) return 0;
  return (x % mod + mod) % mod;
}

uint32_t* crt_mapping(uint32_t N1, uint32_t N2) {
  uint32_t N = N1 * N2;
  auto M1 = (uint32_t)composite_mod_multi_inverse((int_fast64_t)N2,
                                                       (int_fast64_t)N1);
  auto M2 = (uint32_t)composite_mod_multi_inverse((int_fast64_t)N1,
                                                       (int_fast64_t)N2);

  auto* perm = new uint32_t[N * 2];
  for (size_t i = 0, linear_index = 0; i < N1; i++)
    for (size_t j = 0; j < N2; j++, linear_index++)
      perm[linear_index] = ((i) * N2 * M1 + (j) * N1 * M2) % N;

  for (size_t i = 0, linear_index = 0; i < N1; i++)
    for (size_t j = 0; j < N2; j++, linear_index++)
      perm[linear_index + N] = (j * N1 + i * N2) % N;
  return perm;
}

void factorize(uint_fast64_t n, uint32_t *m, size_t &i) {
  auto factor = getfactor((uint_fast64_t) n);
  if (factor == 1) return;
  if (factor == n) {
    m[i++] = n;
    return;
  }
  factorize(n / factor, m, i);
  factorize(factor, m, i);
}
