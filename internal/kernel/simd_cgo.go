//go:build cgo && (amd64 || arm64)

package kernel

// #cgo CFLAGS: -O3 -std=gnu99
// #cgo noescape kernel_run
// #cgo nocallback kernel_run
// #cgo noescape kernel_row
// #cgo nocallback kernel_row
// #cgo noescape kernel_gather
// #cgo nocallback kernel_gather
// #cgo noescape kernel_run_erf
// #cgo nocallback kernel_run_erf
// #cgo noescape kernel_run_binary
// #cgo nocallback kernel_run_binary
// #include "kernel.h"
// static void kernel_run(kernel_fn f, KERNEL_ARGS) {
//   f(out, row, bias, w, stride, x, k, panels);
// }
// static void kernel_run_erf(kernel_erf_fn f, float *out, const float *x, int64_t n) { f(out, x, n); }
// static void kernel_run_binary(kernel_binary_fn f, float *out, const float *a, int64_t da, const float *b, int64_t db, int64_t n, int op) {
//   f(out, a, da, b, db, n, op);
// }
import "C"

func simdTile(f C.kernel_fn, m, n int) func(out []float32, row int, bias, w []float32, stride int, x []float32, k, panels int) {
	return func(out []float32, row int, bias, w []float32, stride int, x []float32, k, panels int) {
		_, _, _ = out[(panels*m-1)*row+n-1], w[(panels-1)*stride+k*m-1], x[k*n-1]
		var b *C.float
		if bias != nil {
			b = (*C.float)(&bias[:panels*m][0])
		}
		C.kernel_run(f, (*C.float)(&out[0]), C.int64_t(row), b, (*C.float)(&w[0]), C.int64_t(stride), (*C.float)(&x[0]), C.int64_t(k), C.int64_t(panels))
	}
}

func simdRow(y, x, a []float32, step int) {
	if len(y) > 0 && len(a) > 0 {
		_ = x[len(y)-1+(len(a)-1)*step]
		C.kernel_row((*C.float)(&y[0]), (*C.float)(&x[0]), (*C.float)(&a[0]), C.int64_t(step), C.int64_t(len(y)), C.int64_t(len(a)))
	}
}

func simdGather(dst, src []float32, g grid, n int) {
	_, _ = dst[g.planes*g.kh*g.kw*n-1], src[(g.planes-1)*g.plane+(g.kh-1)*g.dy+(g.kw-1)*g.dx+n-1]
	C.kernel_gather((*C.float)(&dst[0]), (*C.float)(&src[0]), C.int64_t(g.planes), C.int64_t(g.plane),
		C.int64_t(g.kh), C.int64_t(g.dy), C.int64_t(g.kw), C.int64_t(g.dx), C.int64_t(n))
}

func simdErf(f C.kernel_erf_fn) func(out, x []float32) {
	return func(out, x []float32) {
		if len(x) > 0 {
			_ = out[len(x)-1]
			C.kernel_run_erf(f, (*C.float)(&out[0]), (*C.float)(&x[0]), C.int64_t(len(x)))
		}
	}
}

func simdBinary(f C.kernel_binary_fn) func(op Binary, out, a []float32, da int, b []float32, db int) {
	return func(op Binary, out, a []float32, da int, b []float32, db int) {
		n := len(out)
		if n < 16 { // the call would take longer
			binaryGo(op, out, a, da, b, db)
			return
		}
		_, _ = a[(n-1)*da], b[(n-1)*db]
		C.kernel_run_binary(f, (*C.float)(&out[0]), (*C.float)(&a[0]), C.int64_t(da), (*C.float)(&b[0]), C.int64_t(db), C.int64_t(n), C.int(op))
	}
}
