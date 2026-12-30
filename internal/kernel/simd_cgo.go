//go:build cgo && (amd64 || arm64)

package kernel

// #cgo CFLAGS: -O3 -std=gnu99
// #include "kernel.h"
// static void kernel_run(kernel_fn f, KERNEL_ARGS) {
//   f(out, row, bias, w, stride, x, k, panels);
// }
// static void kernel_run_erf(kernel_erf_fn f, float *out, const float *x, int64_t n) { f(out, x, n); }
// static void kernel_run_binary(kernel_binary_fn f, BINARY_ARGS) {
//   f(out, n, a, da, rowa, b, db, rowb, rows, op);
// }
// static void kernel_run_rows(kernel_rows_fn f, ROWS_ARGS) {
//   f(out, n, bias, x, w, off, k, rows, dx, groups, gx, gw);
// }
import "C"

import "unsafe"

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

func simdRows(f C.kernel_rows_fn) func(l lines, out, bias, x, w []float32, off []int64) {
	return func(l lines, out, bias, x, w []float32, off []int64) {
		l.check(len(out), len(x), len(w), off)
		var b *C.float
		if bias != nil {
			b = (*C.float)(&bias[:l.groups][0])
		}
		C.kernel_run_rows(f, (*C.float)(&out[0]), C.int64_t(l.n), b, (*C.float)(&x[0]), (*C.float)(&w[0]),
			(*C.int64_t)(unsafe.Pointer(&off[0])), C.int64_t(len(off)), C.int64_t(l.rows), C.int64_t(l.dx), C.int64_t(l.groups), C.int64_t(l.gx), C.int64_t(l.gw))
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

func simdMax(out, x []float32, n int) {
	if len(out) > 0 {
		_ = x[len(out)*n-1]
		C.kernel_max((*C.float)(&out[0]), (*C.float)(&x[0]), C.int64_t(n), C.int64_t(len(out)))
	}
}

func simdBinary(f C.kernel_binary_fn) func(op Binary, out []float32, n int, a, b operand[float32]) {
	return func(op Binary, out []float32, n int, a, b operand[float32]) {
		if len(out) < 16 { // the call would take longer
			binaryGo(op, out, n, a, b)
			return
		}
		rows := len(out) / n
		_, _ = a.x[(rows-1)*a.row+(n-1)*a.step], b.x[(rows-1)*b.row+(n-1)*b.step]
		C.kernel_run_binary(f, (*C.float)(&out[0]), C.int64_t(n), (*C.float)(&a.x[0]), C.int64_t(a.step), C.int64_t(a.row),
			(*C.float)(&b.x[0]), C.int64_t(b.step), C.int64_t(b.row), C.int64_t(rows), C.int(op))
	}
}
