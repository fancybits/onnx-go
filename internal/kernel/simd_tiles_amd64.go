//go:build cgo

package kernel

// #include "kernel.h"
import "C"

import (
	"runtime"

	"golang.org/x/sys/cpu"
)

func init() {
	tiles32 = append(tiles32, tile[float32]{name: "sse2", m: 4, n: 8, run: simdTile(C.kernel_fn(C.kernel_sse2_4x8)), row: simdRow, gather: simdGather})
	// GCC does not align the stack for 32-byte vectors on Windows, and crashes
	// where it has to save one (https://gcc.gnu.org/bugzilla/show_bug.cgi?id=54412).
	avx2 := C.kernel_avx2_6x16()
	if avx2 != nil && cpu.X86.HasAVX2 && cpu.X86.HasFMA && runtime.GOOS != "windows" {
		tiles32 = append(tiles32, tile[float32]{name: "avx2", m: 6, n: 16, run: simdTile(avx2), row: simdRow, gather: simdGather})
	}
}
