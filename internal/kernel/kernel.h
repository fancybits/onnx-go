#ifndef ONNX_GO_KERNEL_H
#define ONNX_GO_KERNEL_H

#include <stdint.h>

// For each of the panels, with M and N the size of a tile:
//   out[m][n] = bias[m] + sum over k of w[k][m] * x[k][n]
// The rows of out, panels * M of them, are row floats apart. Without a bias the
// sums are added to what out holds. w has one panel every stride floats, each
// (k, M). x is (k, N) and the same for all panels.
#define KERNEL_ARGS                                                            \
  float *out, int64_t row, const float *bias, const float *w, int64_t stride,  \
      const float *x, int64_t k, int64_t panels

typedef void (*kernel_fn)(KERNEL_ARGS);

#if defined(__aarch64__)
void kernel_neon_8x8(KERNEL_ARGS);
void kernel_neon_8x12(KERNEL_ARGS);
#elif defined(__x86_64__)
void kernel_sse2_4x8(KERNEL_ARGS);
void kernel_sse2_8x4(KERNEL_ARGS);
// Returns NULL if the compiler cannot build it.
kernel_fn kernel_avx2_6x16(void);
#endif

// out[i] = erf(x[i]), or x[i] * (erf(x[i] / sqrt(2)) + 1) / 2, or 0 if x[i] < 0 and
// x[i] if not, which leaves a NaN and -0 as they are
typedef void (*kernel_erf_fn)(float *out, const float *x, int64_t n);

// For each of the rows, with da and db 0 or 1, and op one of + - * /:
//   out[r*n + i] = a[r*rowa + i*da] op b[r*rowb + i*db]
#define BINARY_ARGS                                                            \
  float *out, int64_t n, const float *a, int64_t da, int64_t rowa,             \
      const float *b, int64_t db, int64_t rowb, int64_t rows, int op

typedef void (*kernel_binary_fn)(BINARY_ARGS);

void kernel_erf(float *out, const float *x, int64_t n);
void kernel_gelu(float *out, const float *x, int64_t n);
void kernel_relu(float *out, const float *x, int64_t n);
void kernel_binary(BINARY_ARGS);
#if defined(__x86_64__)
// Return NULL like kernel_avx2_6x16.
kernel_erf_fn kernel_avx2_erf(void);
kernel_erf_fn kernel_avx2_gelu(void);
kernel_erf_fn kernel_avx2_relu(void);
kernel_binary_fn kernel_avx2_binary(void);
#endif

// out[i] = the largest of the n elements of row i of x, or NaN if one of them is
void kernel_max(float *out, const float *x, int64_t n, int64_t rows);

// Copies n elements, 4, 8, 12 or 16, for each of kw steps of dx in each of kh steps of
// dy in each of the planes, one after the other.
void kernel_gather(float *dst, const float *src, int64_t planes, int64_t plane,
                   int64_t kh, int64_t dy, int64_t kw, int64_t dx, int64_t n);

// For each of the groups, with g its number, and each r of its rows:
//   out[(g*rows + r)*n + i] = bias[g] + sum over t of w[g*gw + t] * x[g*gx + r*dx + off[t] + i]
// for n elements and k terms. Without a bias the sums are added to what out holds.
#define ROWS_ARGS                                                              \
  float *out, int64_t n, const float *bias, const float *x, const float *w,    \
      const int64_t *off, int64_t k, int64_t rows, int64_t dx, int64_t groups, \
      int64_t gx, int64_t gw

typedef void (*kernel_rows_fn)(ROWS_ARGS);

void kernel_rows(ROWS_ARGS);
#if defined(__x86_64__)
kernel_rows_fn kernel_avx2_rows(void); // NULL like kernel_avx2_6x16
#endif

// y[i] += sum over t of a[t] * x[i + t*step], for n elements and k terms
void kernel_row(float *y, const float *x, const float *a, int64_t step,
                int64_t n, int64_t k);

#endif
