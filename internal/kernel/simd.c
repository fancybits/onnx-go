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
  for (int64_t p = 0; p < panels; p++, out += M * row) {                       \
    const float *wp = w + p * stride, *xp = x;                                 \
    ROWS(DECLARE)                                                              \
    if (bias) {                                                                \
      const float *b = bias + p * M;                                           \
      ROWS(FILL)                                                               \
    } else {                                                                   \
      ROWS(LOAD)                                                               \
    }                                                                          \
    for (int64_t i = 0; i < k; i++, wp += M, xp += 2 * LANES) {                \
      VEC x0 = LD(xp), x1 = LD(xp + LANES);                                    \
      STEPS(ROWS)                                                              \
    }                                                                          \
    ROWS(STORE)                                                                \
  }

#define DECLARE(m) VEC a##m, b##m;
#define FILL(m) a##m = b##m = DUP(b[m]);
#define LOAD(m) a##m = LD(out + row * m); b##m = LD(out + row * m + WIDTH / 2);
#define STORE(m) ST(out + row * m, a##m); ST(out + row * m + WIDTH / 2, b##m);
#define STEPS(ROWS) ROWS(STEP)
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

// ROWS computes kernel_rows, up to 8 vectors at a time. If the last elements don't fill
// one, they are computed together with some from before them, from what out held at
// the start.
#define FEW(F) F(0) F(1) F(2) F(3)
#define MANY(F) FEW(F) F(4) F(5) F(6) F(7)
#define ONE(F) F(0)
#define ROWS_START(j) VEC y##j = bias ? b : LD(out + i + j * lanes);
#define ROWS_TERM(j) y##j = MADD(y##j, LD(xt + j * lanes), s);
#define ROWS_END(j) ST(out + i + j * lanes, y##j);
#define ROWS_BLOCK(VECS)                                                       \
    VECS(ROWS_START)                                                           \
    for (int64_t t = 0; t < k; t++) {                                          \
      const float *xt = from + off[t] + i;                                     \
      const VEC s = LOAD_DUP(w + t);                                           \
      VECS(ROWS_TERM)                                                          \
    }                                                                          \
    VECS(ROWS_END)
#define ROWS(LANES, LANE_MADD)                                                 \
  enum { lanes = LANES };                                                      \
  for (int64_t g = 0; g < groups; g++, x += gx, w += gw) {                     \
    const VEC b = DUP(bias ? bias[g] : 0);                                     \
    const float *from = x;                                                     \
    for (int64_t r = 0; r < rows; r++, from += dx, out += n) {                 \
      int64_t i = 0;                                                           \
      if (n < lanes) {                                                         \
        for (; i < n; i++) {                                                   \
          float y = bias ? bias[g] : out[i];                                   \
          for (int64_t t = 0; t < k; t++) y = LANE_MADD(y, from[off[t] + i], w[t]); \
          out[i] = y;                                                          \
        }                                                                      \
        continue;                                                              \
      }                                                                        \
      VEC last = bias ? b : LD(out + n - lanes);                               \
      for (; i + 8 * lanes <= n; i += 8 * lanes) { ROWS_BLOCK(MANY) }          \
      for (; i + 4 * lanes <= n; i += 4 * lanes) { ROWS_BLOCK(FEW) }           \
      for (; i + lanes <= n; i += lanes) { ROWS_BLOCK(ONE) }                   \
      if (i < n) {                                                             \
        i = n - lanes;                                                         \
        for (int64_t t = 0; t < k; t++) last = MADD(last, LD(from + off[t] + i), LOAD_DUP(w + t)); \
        ST(out + i, last);                                                     \
      }                                                                        \
    }                                                                          \
  }

// ERF computes the error function of the vectors v0, v1, ... as r0, r1, ... to
// within a unit in the last place (two without fused operations). Up to 0.92 it is
// a polynomial in v*v (p), above that 1 - exp(q) with q a polynomial in |v|. From
// 4 on the result rounds to 1.
//
// Nearly every operation needs the result of the one before. With two vectors at a
// time a CPU that does not look far ahead has something to do while it waits: a
// quarter less time on a Celeron. With AVX2 it takes 40% more, so there it is one.
// EACH(F) is F(0) or F(0) F(1), and VECTORS how many that is.
#define ERF_A(i) VEC t##i = MIN(DUP(4.0f), ABS(v##i));
#define ERF_B(i) VEC s##i = MUL(v##i, v##i);
#define ERF_C(i) VEC p##i = MADD(DUP(4.99119423e-3f), s##i, DUP(-5.96761703e-4f));
#define ERF_D(i) VEC q##i = MADD(DUP(3.83197126e-4f), t##i, DUP(-1.72853470e-5f));
#define ERF_E(i) VEC u##i = MADD(DUP(2.42546219e-2f), t##i, DUP(-3.88396438e-3f));
#define ERF_F(i) p##i = MADD(DUP(-2.67681349e-2f), p##i, s##i);
#define ERF_G(i) q##i = MADD(u##i, q##i, MUL(t##i, t##i));
#define ERF_H(i) p##i = MADD(DUP(1.12819925e-1f), p##i, s##i);
#define ERF_I(i) q##i = MADD(DUP(-1.06777877e-1f), q##i, t##i);
#define ERF_J(i) p##i = MADD(DUP(-3.76125336e-1f), p##i, s##i);
#define ERF_K(i) q##i = MADD(DUP(-6.34846687e-1f), q##i, t##i);
#define ERF_L(i) p##i = MADD(DUP(1.28379166e-1f), p##i, s##i);
#define ERF_M(i) q##i = MADD(DUP(-1.28717512e-1f), q##i, t##i);
#define ERF_N(i) p##i = MADD(v##i, p##i, v##i);
#define ERF_O(i) q##i = MADD(SUB(DUP(0.0f), t##i), q##i, t##i);
#define ERF_P(i) IVEC k##i = ROUND(MUL(q##i, DUP(1.442695f)));
#define ERF_Q(i) VEC f##i = MADD(q##i, FLOAT(k##i), DUP(-6.93145752e-1f));
#define ERF_R(i) f##i = MADD(f##i, FLOAT(k##i), DUP(-1.42860677e-6f));
#define ERF_S(i) VEC e##i = MADD(DUP(8.37312452e-3f), f##i, DUP(1.37805939e-3f));
#define ERF_T(i) e##i = MADD(DUP(4.16695364e-2f), e##i, f##i);
#define ERF_U(i) e##i = MADD(DUP(1.66664720e-1f), e##i, f##i);
#define ERF_V(i) e##i = MADD(DUP(4.99999851e-1f), e##i, f##i);
#define ERF_W(i) e##i = MADD(DUP(1.0f), e##i, f##i);
#define ERF_X(i) e##i = MADD(DUP(1.0f), e##i, f##i);
#define ERF_Y(i) e##i = WITH_SIGN(SUB(DUP(1.0f), MUL(e##i, POW2(k##i))), v##i);
#define ERF_Z(i) VEC r##i = IF_GT(t##i, DUP(0.927734375f), e##i, p##i);
#define ERF                                                                    \
  EACH(ERF_A) EACH(ERF_B) EACH(ERF_C) EACH(ERF_D) EACH(ERF_E) \
  EACH(ERF_F) EACH(ERF_G) EACH(ERF_H) EACH(ERF_I) EACH(ERF_J) \
  EACH(ERF_K) EACH(ERF_L) EACH(ERF_M) EACH(ERF_N) EACH(ERF_O) \
  EACH(ERF_P) EACH(ERF_Q) EACH(ERF_R) EACH(ERF_S) EACH(ERF_T) \
  EACH(ERF_U) EACH(ERF_V) EACH(ERF_W) EACH(ERF_X) EACH(ERF_Y) \
  EACH(ERF_Z)

// MAP runs BODY with the next elements of x in v0, v1, ... and stores the r0, r1,
// ... it sets. The last elements go through a buffer, so that a result never
// depends on the position.
#define MAP(LANES, BODY)                                                       \
  for (int64_t at = 0; at < n; at += VECTORS * LANES) {                        \
    enum { lanes = LANES, all = VECTORS * LANES };                             \
    float buf[all] = {0};                                                      \
    const int64_t m = n - at;                                                  \
    const float *from = x + at;                                                \
    float *to = out + at;                                                      \
    if (m < all) {                                                             \
      for (int64_t j = 0; j < m; j++) buf[j] = from[j];                        \
      from = to = buf;                                                         \
    }                                                                          \
    EACH(MAP_LOAD)                                                             \
    BODY                                                                       \
    EACH(MAP_STORE)                                                            \
    if (m < all)                                                               \
      for (int64_t j = 0; j < m; j++) out[at + j] = buf[j];                    \
  }
#define MAP_LOAD(i) VEC v##i = LD(from + i * lanes);
#define MAP_STORE(i) ST(to + i * lanes, r##i);

#define GELU EACH(GELU_BEFORE) ERF EACH(GELU_AFTER)
#define GELU_BEFORE(i) const VEC x##i = v##i; v##i = MUL(v##i, DUP(0.707106781f));
#define GELU_AFTER(i) r##i = MUL(MUL(x##i, ADD(r##i, DUP(1.0f))), DUP(0.5f));

// MAX_ROWS computes kernel_max. The last elements of a row are compared together
// with some from before them, which makes no difference to the result.
#define MAX_ROWS                                                               \
  for (; rows > 0; rows--, x += n, out++) {                                    \
    float best = x[0];                                                         \
    int64_t i = 0;                                                             \
    if (n >= 4) {                                                              \
      VEC a = LD(x);                                                           \
      if (n >= 16) {                                                           \
        VEC b = LD(x + 4), c = LD(x + 8), d = LD(x + 12);                      \
        for (i = 16; i + 16 <= n; i += 16) {                                   \
          a = MAX(a, LD(x + i));                                               \
          b = MAX(b, LD(x + i + 4));                                           \
          c = MAX(c, LD(x + i + 8));                                           \
          d = MAX(d, LD(x + i + 12));                                          \
        }                                                                      \
        a = MAX(MAX(a, b), MAX(c, d));                                         \
      }                                                                        \
      for (; i + 4 <= n; i += 4) a = MAX(a, LD(x + i));                        \
      a = MAX(a, LD(x + n - 4));                                               \
      float last[4];                                                           \
      ST(last, a);                                                             \
      best = last[0];                                                          \
      for (int j = 1; j < 4; j++)                                              \
        if (last[j] > best || last[j] != last[j]) best = last[j];              \
    } else {                                                                   \
      for (i = 1; i < n; i++)                                                  \
        if (x[i] > best || x[i] != x[i]) best = x[i];                          \
    }                                                                          \
    *out = best;                                                               \
  }

#define RELU EACH(RELU_ONE)
#define RELU_ONE(i) const VEC r##i = IF_GT(DUP(0.0f), v##i, DUP(0.0f), v##i);

// The compiler vectorizes these.
#define BINARY_LOOPS(OP)                                                       \
  if (da && db) {                                                              \
    for (int64_t i = 0; i < n; i++) to[i] = a[i] OP b[i];                      \
  } else if (da) {                                                             \
    const float s = *b;                                                        \
    for (int64_t i = 0; i < n; i++) to[i] = a[i] OP s;                         \
  } else if (db) {                                                             \
    const float s = *a;                                                        \
    for (int64_t i = 0; i < n; i++) to[i] = s OP b[i];                         \
  } else {                                                                     \
    const float s = *a OP *b;                                                  \
    for (int64_t i = 0; i < n; i++) to[i] = s;                                 \
  }

#define BINARY                                                                 \
  for (; rows > 0; rows--, out += n, a += rowa, b += rowb) {                   \
    float *restrict to = out;                                                  \
    switch (op) {                                                              \
    case '+': BINARY_LOOPS(+) break;                                           \
    case '-': BINARY_LOOPS(-) break;                                           \
    case '*': BINARY_LOOPS(*) break;                                           \
    case '/': BINARY_LOOPS(/) break;                                           \
    }                                                                          \
  }

void kernel_binary(BINARY_ARGS) { BINARY }

#if defined(__aarch64__)

#include <arm_neon.h>

#define VECTORS 2
#define EACH(F) F(0) F(1)
#define VEC float32x4_t
#define LD vld1q_f32
#define ST vst1q_f32
#define DUP vdupq_n_f32
#define LOAD_DUP vld1q_dup_f32
#define MADD vfmaq_f32
#define WIDTH 8
#define IVEC int32x4_t
#define MUL vmulq_f32
#define ADD vaddq_f32
#define SUB vsubq_f32
#define ABS vabsq_f32
#define MIN vminq_f32
#define MAX vmaxq_f32 // NaN if either is
#define ROUND vcvtnq_s32_f32
#define FLOAT vcvtq_f32_s32
#define POW2(k) vreinterpretq_f32_s32(vshlq_n_s32(vaddq_s32(k, vdupq_n_s32(127)), 23))
#define WITH_SIGN(x, s) vbslq_f32(vdupq_n_u32(0x80000000), s, x)
#define IF_GT(a, b, x, y) vbslq_f32(vcgtq_f32(a, b), x, y)

void kernel_erf(float *out, const float *x, int64_t n) { MAP(4, ERF) }
void kernel_gelu(float *out, const float *x, int64_t n) { MAP(4, GELU) }
void kernel_relu(float *out, const float *x, int64_t n) { MAP(4, RELU) }
void kernel_max(float *out, const float *x, int64_t n, int64_t rows) { MAX_ROWS }

#if !defined(__clang__) && __GNUC__ < 5
// GCC 4.8, which builds some arm64 releases, gets each weight to the vector
// registers through a general purpose one. That takes twice as long as using
// the lanes of a vector of weights, which it has no intrinsics for.
#undef STEPS
#undef STEP
#define STEPS(ROWS) VEC w0 = LD(wp), w1 = LD(wp + 4); ROWS(STEP)
#define STEP(m) FMLA_LANE(a##m, x0, m < 4 ? w0 : w1, m % 4) FMLA_LANE(b##m, x1, m < 4 ? w0 : w1, m % 4)
#define FMLA_LANE(a, x, w, lane) __asm__("fmla %0.4s, %1.4s, %2.s[%3]" : "+w"(a) : "w"(x), "w"(w), "i"(lane));
#endif

void kernel_neon_8x8(KERNEL_ARGS) {
  TILE(ROWS8, 8, 4)
}

// With three vectors of inputs the 24 sums leave room for two of weights, which
// takes a fifth of the loads away. 16 sums are only just enough to keep four
// multipliers busy while each waits for its last result.
#if defined(__clang__) || __GNUC__ >= 5
#define LANE(a, x, m) a = vfmaq_laneq_f32(a, x, m < 4 ? w0 : w1, m % 4);
#else
#define LANE(a, x, m) FMLA_LANE(a, x, m < 4 ? w0 : w1, m % 4)
#endif
#define DECLARE3(m) VEC a##m, b##m, c##m;
#define FILL3(m) a##m = b##m = c##m = DUP(b[m]);
#define LOAD3(m) a##m = LD(to + row * m); b##m = LD(to + row * m + 4); c##m = LD(to + row * m + 8);
#define STEP3(m) LANE(a##m, x0, m) LANE(b##m, x1, m) LANE(c##m, x2, m)
#define STORE3(m) ST(to + row * m, a##m); ST(to + row * m + 4, b##m); ST(to + row * m + 8, c##m);

void kernel_neon_8x12(KERNEL_ARGS) {
  for (int64_t p = 0; p < panels; p++) {
    const float *wp = w + p * stride, *xp = x;
    float *to = out + p * 8 * row;
    ROWS8(DECLARE3)
    if (bias) {
      const float *b = bias + p * 8;
      ROWS8(FILL3)
    } else {
      ROWS8(LOAD3)
    }
    for (int64_t i = 0; i < k; i++, wp += 8, xp += 12) {
      const VEC x0 = LD(xp), x1 = LD(xp + 4), x2 = LD(xp + 8), w0 = LD(wp), w1 = LD(wp + 4);
      ROWS8(STEP3)
    }
    ROWS8(STORE3)
  }
}

#define FMADD1(a, x, s) __builtin_fmaf(x, s, a)

void kernel_row(float *y, const float *x, const float *a, int64_t step,
                int64_t n, int64_t k) {
  ROW(FMADD1)
}

void kernel_rows(ROWS_ARGS) { ROWS(4, FMADD1) }

#elif defined(__x86_64__)

#include <immintrin.h>

#define LOAD_TURNED(m) a##m = LD(to + row * m); b##m = LD(to + row * (4 + m));
#define STORE_TURNED(m) ST(to + row * m, a##m); ST(to + row * (4 + m), b##m);
#define STEP_TURNED(n) { const __m128 s = _mm_load_ps(xp + 4 * n); a##n = MADD(a##n, w0, s); b##n = MADD(b##n, w1, s); }

// SSE2 is part of amd64, so this one runs everywhere.
#define VECTORS 2
#define EACH(F) F(0) F(1)
#define VEC __m128
#define LD _mm_loadu_ps
#define ST _mm_storeu_ps
#define DUP _mm_set1_ps
#define LOAD_DUP _mm_load1_ps
#define MADD(a, x, s) _mm_add_ps(a, _mm_mul_ps(x, s))
#define WIDTH 8
#define IVEC __m128i
#define MUL _mm_mul_ps
#define ADD _mm_add_ps
#define SUB _mm_sub_ps
#define ABS(x) _mm_andnot_ps(_mm_set1_ps(-0.0f), x)
#define MIN _mm_min_ps // the second one if either is NaN
// NaN if either is
#define MAX(a, b) _mm_or_ps(_mm_max_ps(b, a), _mm_cmpunord_ps(b, b))
#define ROUND _mm_cvtps_epi32
#define FLOAT _mm_cvtepi32_ps
#define POW2(k) _mm_castsi128_ps(_mm_slli_epi32(_mm_add_epi32(k, _mm_set1_epi32(127)), 23))
#define WITH_SIGN(x, s) _mm_or_ps(x, _mm_and_ps(_mm_set1_ps(-0.0f), s))
#define IF_GT(a, b, x, y) sse2_select(_mm_cmpgt_ps(a, b), x, y)

static inline __m128 sse2_select(__m128 m, __m128 x, __m128 y) {
  return _mm_or_ps(_mm_and_ps(m, x), _mm_andnot_ps(m, y));
}

void kernel_erf(float *out, const float *x, int64_t n) { MAP(4, ERF) }
void kernel_gelu(float *out, const float *x, int64_t n) { MAP(4, GELU) }
void kernel_relu(float *out, const float *x, int64_t n) { MAP(4, RELU) }
void kernel_max(float *out, const float *x, int64_t n, int64_t rows) { MAX_ROWS }

void kernel_sse2_4x8(KERNEL_ARGS) {
  TILE(ROWS4, 4, 4)
}

// SSE2 can only multiply by one number after copying it to all elements of a
// vector. On small CPUs that competes with the multiplications. So this one copies
// the inputs, once for all panels, and each vector has the sums of four outputs.
#define SPREAD_TERMS 128 // 8 KiB, so that a panel of weights fits in L1 as well

void kernel_sse2_8x4(KERNEL_ARGS) {
  float spread[SPREAD_TERMS * 16] __attribute__((aligned(16)));
  for (int64_t k0 = 0; k0 < k; k0 += SPREAD_TERMS, bias = NULL) {
    const int64_t terms = k - k0 < SPREAD_TERMS ? k - k0 : SPREAD_TERMS;
    for (int64_t i = 0; i < terms; i++) {
      const __m128 v = _mm_loadu_ps(x + (k0 + i) * 4);
      _mm_store_ps(spread + i * 16, _mm_shuffle_ps(v, v, 0x00));
      _mm_store_ps(spread + i * 16 + 4, _mm_shuffle_ps(v, v, 0x55));
      _mm_store_ps(spread + i * 16 + 8, _mm_shuffle_ps(v, v, 0xaa));
      _mm_store_ps(spread + i * 16 + 12, _mm_shuffle_ps(v, v, 0xff));
    }
    for (int64_t p = 0; p < panels; p++) {
      const float *wp = w + p * stride + k0 * 8, *xp = spread;
      float *to = out + p * 8 * row;
      ROWS4(DECLARE)
      if (bias) {
        a0 = a1 = a2 = a3 = _mm_loadu_ps(bias + p * 8);
        b0 = b1 = b2 = b3 = _mm_loadu_ps(bias + p * 8 + 4);
      } else {
        ROWS4(LOAD_TURNED)
        _MM_TRANSPOSE4_PS(a0, a1, a2, a3);
        _MM_TRANSPOSE4_PS(b0, b1, b2, b3);
      }
      for (int64_t i = 0; i < terms; i++, wp += 8, xp += 16) {
        // The weights of all panels together are too much for the L1 cache.
        _mm_prefetch((const char *)(wp + 64), _MM_HINT_T0);
        const __m128 w0 = _mm_loadu_ps(wp), w1 = _mm_loadu_ps(wp + 4);
        ROWS4(STEP_TURNED)
      }
      _MM_TRANSPOSE4_PS(a0, a1, a2, a3);
      _MM_TRANSPOSE4_PS(b0, b1, b2, b3);
      ROWS4(STORE_TURNED)
    }
  }
}

#define MADD1(a, x, s) ((a) + (x) * (s))

void kernel_row(float *y, const float *x, const float *a, int64_t step,
                int64_t n, int64_t k) {
  ROW(MADD1)
}

void kernel_rows(ROWS_ARGS) { ROWS(4, MADD1) }

#undef VECTORS
#undef EACH
#undef VEC
#undef LD
#undef ST
#undef DUP
#undef LOAD_DUP
#undef MADD
#undef WIDTH
#undef IVEC
#undef MUL
#undef ADD
#undef SUB
#undef ABS
#undef MIN
#undef MAX
#undef ROUND
#undef FLOAT
#undef POW2
#undef WITH_SIGN
#undef IF_GT
#define VECTORS 1
#define EACH(F) F(0)
#define VEC __m256
#define LD _mm256_loadu_ps
#define ST _mm256_storeu_ps
#define DUP _mm256_set1_ps
#define LOAD_DUP _mm256_broadcast_ss
#define MADD(a, x, s) _mm256_fmadd_ps(x, s, a)
#define WIDTH 16
#define IVEC __m256i
#define MUL _mm256_mul_ps
#define ADD _mm256_add_ps
#define SUB _mm256_sub_ps
#define ABS(x) _mm256_andnot_ps(_mm256_set1_ps(-0.0f), x)
#define MIN _mm256_min_ps
#define ROUND _mm256_cvtps_epi32
#define FLOAT _mm256_cvtepi32_ps
#define POW2(k) _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_add_epi32(k, _mm256_set1_epi32(127)), 23))
#define WITH_SIGN(x, s) _mm256_or_ps(x, _mm256_and_ps(_mm256_set1_ps(-0.0f), s))
#define IF_GT(a, b, x, y) _mm256_blendv_ps(y, x, _mm256_cmp_ps(a, b, _CMP_GT_OQ))

// Before 4.9 GCC has these intrinsics only if the whole file is built for AVX2.
// On Windows it does not align the stack for 32-byte vectors, and crashes where
// it saves one (https://gcc.gnu.org/bugzilla/show_bug.cgi?id=54412).
#if defined(__clang__) || (!defined(_WIN32) && (__GNUC__ > 4 || (__GNUC__ == 4 && __GNUC_MINOR__ >= 9)))

// Only for a CPU with AVX2 and FMA.
__attribute__((target("avx2,fma")))
static void avx2_6x16(KERNEL_ARGS) {
  TILE(ROWS6, 6, 8)
}

__attribute__((target("avx2,fma")))
static void avx2_erf(float *out, const float *x, int64_t n) { MAP(8, ERF) }

__attribute__((target("avx2,fma")))
static void avx2_gelu(float *out, const float *x, int64_t n) { MAP(8, GELU) }

__attribute__((target("avx2,fma")))
static void avx2_relu(float *out, const float *x, int64_t n) { MAP(8, RELU) }

#define FMADD1(a, x, s) __builtin_fmaf(x, s, a)

__attribute__((target("avx2,fma")))
static void avx2_rows(ROWS_ARGS) { ROWS(8, FMADD1) }

__attribute__((target("avx2")))
static void avx2_binary(BINARY_ARGS) { BINARY }

kernel_fn kernel_avx2_6x16(void) { return avx2_6x16; }
kernel_erf_fn kernel_avx2_erf(void) { return avx2_erf; }
kernel_erf_fn kernel_avx2_gelu(void) { return avx2_gelu; }
kernel_erf_fn kernel_avx2_relu(void) { return avx2_relu; }
kernel_binary_fn kernel_avx2_binary(void) { return avx2_binary; }
kernel_rows_fn kernel_avx2_rows(void) { return avx2_rows; }

#else

kernel_fn kernel_avx2_6x16(void) { return NULL; }
kernel_erf_fn kernel_avx2_erf(void) { return NULL; }
kernel_erf_fn kernel_avx2_gelu(void) { return NULL; }
kernel_erf_fn kernel_avx2_relu(void) { return NULL; }
kernel_binary_fn kernel_avx2_binary(void) { return NULL; }
kernel_rows_fn kernel_avx2_rows(void) { return NULL; }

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
  if (n == 4) {
    GATHER(4)
  } else if (n == 8) {
    GATHER(8)
  } else if (n == 12) {
    GATHER(12)
  } else if (n == 16) {
    GATHER(16)
  }
}
