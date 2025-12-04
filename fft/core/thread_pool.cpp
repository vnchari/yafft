//
// Created by Vivek Chari on 6/6/24.
//

#include "vector_kernels.h"


struct thread_control {
  std::atomic<bool> dormant = true;
  std::atomic<bool> execute = false;
  uint32_t radix = 0;
  uint32_t N = 0;
  uint32_t num_iter = 0;
  uint32_t other_factor = 0;
  const float* tre = nullptr;
  const float* tim = nullptr;
  float* ore = nullptr;
  float* oim = nullptr;
  void begin_job(uint32_t radix, uint32_t N,uint32_t num_iter,const float* tre,const float* tim,float* ore,float* oim);
};

[[noreturn]] void thread_run(thread_control* control);

struct ThreadPool {
  uint32_t num_threads;
  thread_control* control_array;
  std::vector<std::thread> threads;
  explicit ThreadPool(uint32_t num_threads) {
    this->num_threads = num_threads;
    control_array = new thread_control[num_threads];
    for(int i = 0; i < num_threads; i++) {
      threads.emplace_back(thread_run, control_array + i);
    }
  }

  bool all_done() const {
    bool result = false;
    for(uint32_t i = 0; i < num_threads; i++) {
      result |= control_array[i].execute.load(std::memory_order_relaxed);
    }
    return !result;
  }
 public:

  void activate() {
    for(int i = 0; i < num_threads; i++)
      control_array[i].dormant.store(false);//, std::memory_order_relaxed);
  }

  void deactivate() {
    for(int i = 0; i < num_threads; i++)
      control_array[i].dormant.store(true);//, std::memory_order_relaxed);
  }
};


[[noreturn]] void thread_run(thread_control* control) {
  while(true) {
    while(control->dormant.load());
    while (!control->execute.load());
    uint32_t num_iter = control->num_iter;
    uint32_t N = control->N;
    uint32_t radix = control->radix;
    uint32_t other_factor = N / radix;

    const float * RESTRICTED_POINTER tre = control->tre;
    const float * RESTRICTED_POINTER tim = control->tim;
    float * RESTRICTED_POINTER ore = control->ore;
    float * RESTRICTED_POINTER oim = control->oim;
    switch (radix) {
      case 8:
        for (size_t i = 0; i < num_iter; i++)
          vec_ip_fwd_rad8_ps(other_factor, tre, tim, ore + i * N, oim + i * N);
        break;
      case 4:
        for (size_t i = 0; i < num_iter; i++)
          vec_ip_fwd_rad4_ps(other_factor, tre, tim, ore + i * N, oim + i * N);
        break;
      default:
        __builtin_unreachable();
    }
    control->execute.store(false, std::memory_order_relaxed);
  }
}
void thread_control::begin_job(uint32_t radix, uint32_t N, uint32_t num_iter,
                               const float *tre, const float *tim, float *ore,
                               float *oim) {
  this->radix = radix;
  this->N = N;
  this->num_iter = num_iter;
  this->tre = tre;
  this->tim = tim;
  this->ore = ore;
  this->oim = oim;
  this->execute.store(true, std::memory_order::memory_order_release);
}
