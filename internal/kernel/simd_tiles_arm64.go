//go:build cgo

package kernel

// #include "kernel.h"
import "C"

func init() {
	tiles32 = append(tiles32, tile[float32]{name: "neon", m: 8, n: 8, run: simdTile(C.kernel_fn(C.kernel_neon_8x8)), row: simdRow, gather: simdGather})
}
