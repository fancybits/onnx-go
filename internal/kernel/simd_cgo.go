//go:build cgo && (amd64 || arm64)

package kernel

// #cgo CFLAGS: -O3 -std=gnu99
// #cgo noescape kernel_run
// #cgo nocallback kernel_run
// #cgo noescape kernel_row
// #cgo nocallback kernel_row
// #cgo noescape kernel_gather
// #cgo nocallback kernel_gather
// #include "kernel.h"
// static void kernel_run(kernel_fn f, KERNEL_ARGS) {
//   f(acc, w, stride, x, k, panels);
// }
import "C"

func simdTile(f C.kernel_fn) func(acc, w []float32, stride int, x []float32, k, panels int) {
	return func(acc, w []float32, stride int, x []float32, k, panels int) {
		C.kernel_run(f, (*C.float)(&acc[0]), (*C.float)(&w[0]), C.int64_t(stride), (*C.float)(&x[0]), C.int64_t(k), C.int64_t(panels))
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
