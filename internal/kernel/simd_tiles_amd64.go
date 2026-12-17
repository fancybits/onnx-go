//go:build cgo

package kernel

// #include "kernel.h"
import "C"

import "golang.org/x/sys/cpu"

func init() {
	tiles32 = append(tiles32, tile[float32]{
		name: "sse2", m: 4, n: 8, run: simdTile(C.kernel_fn(C.kernel_sse2_4x8), 4, 8), row: simdRow, gather: simdGather,
		erf: simdErf(C.kernel_erf_fn(C.kernel_erf)), gelu: simdErf(C.kernel_erf_fn(C.kernel_gelu)), binary: simdBinary(C.kernel_binary_fn(C.kernel_binary)),
	})
	// The cpu package also checks that the OS saves the wider registers.
	if avx2 := C.kernel_avx2_6x16(); avx2 != nil && cpu.X86.HasAVX2 && cpu.X86.HasFMA {
		tiles32 = append(tiles32, tile[float32]{
			name: "avx2", m: 6, n: 16, run: simdTile(avx2, 6, 16), row: simdRow, gather: simdGather,
			erf: simdErf(C.kernel_avx2_erf()), gelu: simdErf(C.kernel_avx2_gelu()), binary: simdBinary(C.kernel_avx2_binary()),
		})
	}
}
