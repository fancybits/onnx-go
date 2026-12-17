//go:build cgo

package kernel

// #include "kernel.h"
import "C"

import (
	"runtime"

	"golang.org/x/sys/cpu"
)

func init() {
	tiles32 = append(tiles32, tile[float32]{
		name: "sse2", m: 4, n: 8, run: simdTile(C.kernel_fn(C.kernel_sse2_4x8), 4, 8), row: simdRow, gather: simdGather,
		erf: simdErf(C.kernel_erf_fn(C.kernel_erf)), binary: simdBinary(C.kernel_binary_fn(C.kernel_binary)),
	})
	// GCC does not align the stack for 32-byte vectors on Windows, and crashes
	// where it has to save one (https://gcc.gnu.org/bugzilla/show_bug.cgi?id=54412).
	avx2 := C.kernel_avx2_6x16()
	if avx2 != nil && cpu.X86.HasAVX2 && cpu.X86.HasFMA && runtime.GOOS != "windows" {
		tiles32 = append(tiles32, tile[float32]{
			name: "avx2", m: 6, n: 16, run: simdTile(avx2, 6, 16), row: simdRow, gather: simdGather,
			erf: simdErf(C.kernel_avx2_erf()), binary: simdBinary(C.kernel_avx2_binary()),
		})
	}
}
