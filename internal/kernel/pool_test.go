package kernel

import (
	"math"
	"math/rand"
	"testing"

	"github.com/stretchr/testify/require"
)

func TestMean(t *testing.T) {
	r := rand.New(rand.NewSource(1))
	for n := 1; n < 40; n++ {
		x := make([]float64, 5*n)
		want := make([]float64, 5)
		for i := range x {
			x[i] = float64(r.Intn(100)) // which add up without rounding
			want[i/n] += x[i]
		}
		for i := range want {
			want[i] /= float64(n)
		}
		out := make([]float64, 5)
		Mean(1, out, x, n)
		require.Equal(t, want, out, "%d elements", n)
	}
	x := random[float32](r, 300*1001)
	want, out := make([]float32, 300), make([]float32, 300)
	Mean(1, want, x, 1001)
	for threads := 2; threads < 5; threads++ {
		Mean(threads, out, x, 1001)
		require.Equal(t, want, out)
	}
}

func TestMaxPool(t *testing.T) {
	r := rand.New(rand.NewSource(1))
	inf, nan := float32(math.Inf(1)), float32(math.NaN())
	for i := 0; i < 3000; i++ {
		p := Pool{
			H: 1 + r.Intn(9), W: 1 + r.Intn(9), KH: 1 + r.Intn(4), KW: 1 + r.Intn(4),
			PadH: r.Intn(5), PadW: r.Intn(5), StrideH: 1 + r.Intn(3), StrideW: 1 + r.Intn(3),
		}
		// The padding at the end can be anything too
		p.OH, p.OW = 1+r.Intn(8), 1+r.Intn(8)
		const planes = 3
		x := random[float32](r, planes*p.H*p.W)
		for j := range x {
			switch r.Intn(12) {
			case 0:
				x[j] = -inf
			case 1:
				x[j] = nan
			}
		}
		want := make([]float32, planes*p.OH*p.OW)
		for o := range want {
			want[o] = -inf
			plane, oy, ox := o/(p.OH*p.OW), o/p.OW%p.OH, o%p.OW
			for ky := 0; ky < p.KH; ky++ {
				for kx := 0; kx < p.KW; kx++ {
					y, z := oy*p.StrideH-p.PadH+ky, ox*p.StrideW-p.PadW+kx
					if y < 0 || y >= p.H || z < 0 || z >= p.W {
						continue
					}
					if v := x[(plane*p.H+y)*p.W+z]; v > want[o] {
						want[o] = v
					}
				}
			}
		}
		out := make([]float32, len(want))
		MaxPool(1, p, out, x)
		require.Equal(t, want, out, "%+v", p)
	}

	p := Pool{H: 90, W: 80, OH: 45, OW: 40, KH: 2, KW: 2, StrideH: 2, StrideW: 2}
	x := random[float64](r, 20*90*80)
	want, out := make([]float64, 20*45*40), make([]float64, 20*45*40)
	MaxPool(1, p, want, x)
	for threads := 2; threads < 5; threads++ {
		MaxPool(threads, p, out, x)
		require.Equal(t, want, out)
	}
}

func TestMatMulSet(t *testing.T) {
	r := rand.New(rand.NewSource(1))
	const m, k, n = 7, 90, 37
	x, w := random[float32](r, m*k), random[float32](r, k*n)
	want, out := make([]float32, m*n), make([]float32, m*n)
	NewMatMul(w, k, n).Run(1, want, x)
	product := NewMatMul(random[float32](r, k*n), k, n)
	product.Set(w)
	product.Run(1, out, x)
	require.Equal(t, want, out)
}
