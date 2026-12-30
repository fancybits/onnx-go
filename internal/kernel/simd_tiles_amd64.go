//go:build cgo

package kernel

// #include "kernel.h"
import "C"

import "golang.org/x/sys/cpu"

func init() {
	sse2 := tile[float32]{
		name: "sse2-4x8", m: 4, n: 8, run: simdTile(C.kernel_fn(C.kernel_sse2_4x8), 4, 8), row: simdRow, rows: simdRows(C.kernel_rows_fn(C.kernel_rows)), gather: simdGather,
		erf: simdErf(C.kernel_erf_fn(C.kernel_erf)), gelu: simdErf(C.kernel_erf_fn(C.kernel_gelu)), relu: simdErf(C.kernel_erf_fn(C.kernel_relu)),
		max: simdMax, binary: simdBinary(C.kernel_binary_fn(C.kernel_binary)),
	}
	wide := sse2
	wide.name, wide.m, wide.n, wide.run = "sse2-8x4", 8, 4, simdTile(C.kernel_fn(C.kernel_sse2_8x4), 8, 4)
	sse2.wide = &wide
	tiles32 = append(tiles32, wide, sse2)
	// The cpu package also checks that the OS saves the wider registers.
	if avx2 := C.kernel_avx2_6x16(); avx2 != nil && cpu.X86.HasAVX2 && cpu.X86.HasFMA {
		tiles32 = append(tiles32, tile[float32]{
			name: "avx2", m: 6, n: 16, run: simdTile(avx2, 6, 16), row: simdRow, rows: simdRows(C.kernel_avx2_rows()), gather: simdGather,
			erf: simdErf(C.kernel_avx2_erf()), gelu: simdErf(C.kernel_avx2_gelu()), relu: simdErf(C.kernel_avx2_relu()),
			max: simdMax, binary: simdBinary(C.kernel_avx2_binary()),
		})
	}
}
