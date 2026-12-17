//go:build cgo && (amd64 || arm64)

#include <string.h>

#include "kernel.h"

// Every accumulator of a tile is a variable of its own, and the loops over them
// are written out. With an array GCC stores the accumulators back to the stack
// in each iteration, which halves the speed.

#define ROWS4(F) F(0) F(1) F(2) F(3)
#define ROWS6(F) ROWS4(F) F(4) F(5)
#define ROWS8(F) ROWS6(F) F(6) F(7)

#define TILE(ROWS, M, LANES)                                                   \
  for (int64_t p = 0; p < panels; p++, acc += M * 2 * LANES) {                 \
    const float *wp = w + p * stride, *xp = x;                                 \
    ROWS(LOAD)                                                                 \
    for (int64_t i = 0; i < k; i++, wp += M, xp += 2 * LANES) {                \
      VEC x0 = LD(xp), x1 = LD(xp + LANES);                                    \
      ROWS(STEP)                                                               \
    }                                                                          \
    ROWS(STORE)                                                                \
  }

#define LOAD(m) VEC a##m = LD(acc + WIDTH * m), b##m = LD(acc + WIDTH * m + WIDTH / 2);
#define STORE(m) ST(acc + WIDTH * m, a##m); ST(acc + WIDTH * m + WIDTH / 2, b##m);
#define STEP(m) { VEC s = DUP(wp[m]); a##m = MADD(a##m, x0, s); b##m = MADD(b##m, x1, s); }

// ROW computes kernel_row with the vectors above, 16 elements at a time and then
// 4. The rest goes one by one.
#define ROW(LANE_MADD)                                                         \
  int64_t i = 0;                                                               \
  for (; i + 16 <= n; i += 16) {                                               \
    VEC y0 = LD(y + i), y1 = LD(y + i + 4), y2 = LD(y + i + 8), y3 = LD(y + i + 12); \
    for (int64_t t = 0; t < k; t++) {                                          \
      const float *xt = x + i + t * step;                                      \
      VEC s = DUP(a[t]);                                                       \
      y0 = MADD(y0, LD(xt), s);                                                \
      y1 = MADD(y1, LD(xt + 4), s);                                            \
      y2 = MADD(y2, LD(xt + 8), s);                                            \
      y3 = MADD(y3, LD(xt + 12), s);                                           \
    }                                                                          \
    ST(y + i, y0); ST(y + i + 4, y1); ST(y + i + 8, y2); ST(y + i + 12, y3);   \
  }                                                                            \
  for (; i + 4 <= n; i += 4) {                                                 \
    VEC y0 = LD(y + i);                                                        \
    for (int64_t t = 0; t < k; t++) y0 = MADD(y0, LD(x + i + t * step), DUP(a[t])); \
    ST(y + i, y0);                                                             \
  }                                                                            \
  for (; i < n; i++)                                                           \
    for (int64_t t = 0; t < k; t++) y[i] = LANE_MADD(y[i], x[i + t * step], a[t]);

#if defined(__aarch64__)

#include <arm_neon.h>

#define VEC float32x4_t
#define LD vld1q_f32
#define ST vst1q_f32
#define DUP vdupq_n_f32
#define MADD vfmaq_f32
#define WIDTH 8

void kernel_neon_8x8(KERNEL_ARGS) {
  TILE(ROWS8, 8, 4)
}

#define FMADD1(a, x, s) __builtin_fmaf(x, s, a)

void kernel_row(float *y, const float *x, const float *a, int64_t step,
                int64_t n, int64_t k) {
  ROW(FMADD1)
}

#elif defined(__x86_64__)

#include <immintrin.h>

// SSE2 is part of amd64, so this one runs everywhere.
#define VEC __m128
#define LD _mm_loadu_ps
#define ST _mm_storeu_ps
#define DUP _mm_set1_ps
#define MADD(a, x, s) _mm_add_ps(a, _mm_mul_ps(x, s))
#define WIDTH 8

void kernel_sse2_4x8(KERNEL_ARGS) {
  TILE(ROWS4, 4, 4)
}

#define MADD1(a, x, s) ((a) + (x) * (s))

void kernel_row(float *y, const float *x, const float *a, int64_t step,
                int64_t n, int64_t k) {
  ROW(MADD1)
}

#undef VEC
#undef LD
#undef ST
#undef DUP
#undef MADD
#undef WIDTH
#define VEC __m256
#define LD _mm256_loadu_ps
#define ST _mm256_storeu_ps
#define DUP _mm256_set1_ps
#define MADD(a, x, s) _mm256_fmadd_ps(x, s, a)
#define WIDTH 16

// Before 4.9 GCC has these intrinsics only if the whole file is built for AVX2.
#if defined(__clang__) || __GNUC__ > 4 || (__GNUC__ == 4 && __GNUC_MINOR__ >= 9)

// Only for a CPU with AVX2 and FMA.
__attribute__((target("avx2,fma")))
static void avx2_6x16(KERNEL_ARGS) {
  TILE(ROWS6, 6, 8)
}

kernel_fn kernel_avx2_6x16(void) { return avx2_6x16; }

#else

kernel_fn kernel_avx2_6x16(void) { return NULL; }

#endif

#endif

#define GATHER(N)                                                              \
  for (int64_t p = 0; p < planes; p++)                                         \
    for (int64_t y = 0; y < kh; y++)                                           \
      for (int64_t x = 0; x < kw; x++, dst += N)                               \
        memcpy(dst, src + p * plane + y * dy + x * dx, N * sizeof(float));

void kernel_gather(float *dst, const float *src, int64_t planes, int64_t plane,
                   int64_t kh, int64_t dy, int64_t kw, int64_t dx, int64_t n) {
  // With a constant size memcpy is a load and a store.
  if (n == 8) {
    GATHER(8)
  } else if (n == 16) {
    GATHER(16)
  }
}
