//go:build cgo

package kernel

// #include "kernel.h"
import "C"

func init() {
	neon := tile[float32]{
		name: "neon-8x8", m: 8, n: 8, run: simdTile(C.kernel_fn(C.kernel_neon_8x8), 8, 8), row: simdRow, rows: simdRows(C.kernel_rows_fn(C.kernel_rows)), gather: simdGather,
		erf: simdErf(C.kernel_erf_fn(C.kernel_erf)), gelu: simdErf(C.kernel_erf_fn(C.kernel_gelu)), relu: simdErf(C.kernel_erf_fn(C.kernel_relu)),
		max: simdMax, binary: simdBinary(C.kernel_binary_fn(C.kernel_binary)),
	}
	wide := neon
	wide.name, wide.n, wide.run = "neon-8x12", 12, simdTile(C.kernel_fn(C.kernel_neon_8x12), 8, 12)
	tiles32 = append(tiles32, neon, wide)
}
