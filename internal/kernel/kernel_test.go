package kernel

import (
	"fmt"
	"math"
	"math/rand"
	"testing"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
)

func random[T Float](r *rand.Rand, n int) []T {
	x := make([]T, n)
	for i := range x {
		x[i] = T(r.Float64()*2 - 1)
	}
	return x
}

// reference computes the convolution from its definition.
func reference[T Float](s Shape, filter, bias, x []T) []float64 {
	out := make([]float64, 0, s.N*s.Out*s.OH*s.OW)
	perGroup := s.C / s.Group
	for n := 0; n < s.N; n++ {
		for o := 0; o < s.Out; o++ {
			for oy := 0; oy < s.OH; oy++ {
				for ox := 0; ox < s.OW; ox++ {
					sum := 0.0
					if bias != nil {
						sum = float64(bias[o])
					}
					for c := 0; c < perGroup; c++ {
						for ky := 0; ky < s.KH; ky++ {
							for kx := 0; kx < s.KW; kx++ {
								iy, ix := oy*s.StrideH+ky*s.DilationH-s.PadH, ox*s.StrideW+kx*s.DilationW-s.PadW
								if iy < 0 || iy >= s.H || ix < 0 || ix >= s.W {
									continue
								}
								plane := n*s.C + o/(s.Out/s.Group)*perGroup + c
								sum += float64(filter[((o*perGroup+c)*s.KH+ky)*s.KW+kx]) * float64(x[(plane*s.H+iy)*s.W+ix])
							}
						}
					}
					out = append(out, sum)
				}
			}
		}
	}
	return out
}

func assertClose[T Float](t *testing.T, want []float64, got []T, terms int) {
	t.Helper()
	require.Len(t, got, len(want))
	eps := 1.2e-7
	if _, ok := any(got).([]float64); ok {
		eps = 2.3e-16
	}
	for i := range want {
		if math.Abs(want[i]-float64(got[i])) > eps*float64(terms+1) {
			t.Fatalf("element %d: want %v, got %v", i, want[i], got[i])
		}
	}
}

func randomShape(r *rand.Rand) Shape {
	for {
		s := Shape{
			N: 1 + r.Intn(3), H: 1 + r.Intn(9), W: 1 + r.Intn(40),
			KH: 1 + r.Intn(3), KW: 1 + r.Intn(7), Group: 1,
			StrideH: 1 + r.Intn(3), StrideW: 1 + r.Intn(3), DilationH: 1 + r.Intn(3), DilationW: 1 + r.Intn(4),
			PadH: r.Intn(4), PadW: r.Intn(9),
		}
		if r.Intn(2) == 0 {
			s.H, s.KH, s.PadH, s.StrideW = 1, 1, 0, 1
		}
		if r.Intn(3) == 0 {
			s.Group = 1 + r.Intn(5)
		}
		s.C, s.Out = s.Group*(1+r.Intn(5)), s.Group*(1+r.Intn(20))
		if r.Intn(4) == 0 {
			s.C, s.KW = s.Group*(50+r.Intn(60)), 7 // more terms than fit in a block
		}
		s.OH = (s.H + s.PadH + r.Intn(4) - (s.KH-1)*s.DilationH - 1 + s.StrideH) / s.StrideH
		s.OW = (s.W + s.PadW + r.Intn(9) - (s.KW-1)*s.DilationW - 1 + s.StrideW) / s.StrideW
		if s.OH > 0 && s.OW > 0 {
			return s
		}
	}
}

func testConv[T Float](t *testing.T, tl tile[T]) {
	r := rand.New(rand.NewSource(1))
	for i := 0; i < 400; i++ {
		s := randomShape(r)
		filter := random[T](r, s.Out*s.C/s.Group*s.KH*s.KW)
		var bias []T
		if r.Intn(2) == 0 {
			bias = random[T](r, s.Out)
		}
		c := newConv(tl, s, filter, bias)
		for run := 0; run < 2; run++ { // whatever the first leaves behind must not matter
			x := random[T](r, s.N*s.C*s.H*s.W)
			out := random[T](r, s.N*s.Out*s.OH*s.OW)
			c.run(1, out, x)
			assertClose(t, reference(s, filter, bias, x), out, len(filter)/s.Out)
			for _, threads := range []int{2, 3, 8} {
				again := random[T](r, len(out))
				c.run(threads, again, x)
				require.Equal(t, out, again, "%d threads, %+v", threads, s)
			}
		}
	}
}

func testMatMul[T Float](t *testing.T, tl tile[T]) {
	r := rand.New(rand.NewSource(1))
	for i := 0; i < 400; i++ {
		m, k, n := 1+r.Intn(40), 1+r.Intn(40), 1+r.Intn(40)
		if r.Intn(4) == 0 {
			k += 500
		}
		w := random[T](r, k*n)
		p := &MatMul[T]{w: pack(tl, w, n, 1, k, n, nil)}
		for run := 0; run < 2; run++ {
			a, out := random[T](r, m*k), random[T](r, m*n)
			want := make([]float64, m*n)
			for i := range want {
				for t := 0; t < k; t++ {
					want[i] += float64(a[i/n*k+t]) * float64(w[t*n+i%n])
				}
			}
			p.run(1, out, a)
			assertClose(t, want, out, k)
			again := random[T](r, len(out))
			p.run(1+i%8, again, a)
			require.Equal(t, out, again, "%d threads", 1+i%8)
		}
	}
}

func TestKernels(t *testing.T) {
	for _, tl := range tiles32 {
		tl := tl
		t.Run(tl.name, func(t *testing.T) {
			testConv(t, tl)
			testMatMul(t, tl)
		})
	}
	t.Run("float64", func(t *testing.T) {
		testConv(t, tile64)
		testMatMul(t, tile64)
	})
}

// A product of 0 and infinity is NaN, so the zeros that fill up a tile must
// not reach the result, nor may padding.
func TestInfinity(t *testing.T) {
	inf := float32(math.Inf(1))
	for _, tl := range tiles32 {
		for _, out := range []int{1, 3} {
			s := Shape{N: 1, C: 1, H: 1, W: 3, Out: out, KH: 1, KW: 1, OH: 1, OW: 3, Group: 1, StrideH: 1, StrideW: 1, DilationH: 1, DilationW: 1}
			got := make([]float32, 3*out)
			newConv(tl, s, []float32{1, 1, 1}[:out], nil).Run(1, got, []float32{1, inf, -2})
			assert.Equal(t, []float32{1, inf, -2}, got[:3], "%s, %d outputs", tl.name, out)
		}
		got := make([]float32, 2)
		(&MatMul[float32]{w: pack(tl, []float32{1}, 1, 1, 1, 1, nil)}).Run(1, got, []float32{inf, 1})
		assert.Equal(t, []float32{inf, 1}, got, tl.name)
	}
}

func TestEmpty(t *testing.T) {
	NewMatMul([]float32{1, 2}, 1, 2).Run(4, nil, nil)
	for _, tl := range tiles32 {
		out := []float32{7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7}
		(&MatMul[float32]{w: pack(tl, nil, 5, 1, 0, 5, nil)}).Run(4, out, nil)
		assert.Equal(t, make([]float32, 15), out)
	}
}

// Convolutions with one output channel per group that are large enough to be computed
// in blocks, by loops of every width.
func TestSingle(t *testing.T) {
	r := rand.New(rand.NewSource(1))
	for i := 0; i < 60; i++ {
		s := Shape{
			N: 1 + r.Intn(2), H: 1 + r.Intn(60), W: 1 + r.Intn(200), Group: 1 + r.Intn(12),
			KH: 1 + r.Intn(5), KW: 1 + r.Intn(5), StrideH: 1 + r.Intn(2), StrideW: 1 + r.Intn(3),
			DilationH: 1 + r.Intn(2), DilationW: 1 + r.Intn(3), PadH: r.Intn(3), PadW: r.Intn(3),
		}
		if i%3 == 0 {
			s.PadH, s.PadW, s.StrideW = 0, 0, 1 // the inputs are used where they are
		}
		if i%5 == 0 {
			s.H, s.DilationH = s.H+100, 1+r.Intn(30) // the filter reaches further than a block
		}
		s.Out, s.C = s.Group, s.Group*(1+r.Intn(3))
		s.OH, s.OW = (s.H+2*s.PadH-(s.KH-1)*s.DilationH-1+s.StrideH)/s.StrideH, (s.W+2*s.PadW-(s.KW-1)*s.DilationW-1+s.StrideW)/s.StrideW
		if s.OH < 1 || s.OW < 1 {
			continue
		}
		filter, bias, x := random[float32](r, s.C*s.KH*s.KW), random[float32](r, s.Out), random[float32](r, s.N*s.C*s.H*s.W)
		want := reference(s, filter, bias, x)
		for _, tl := range tiles32 {
			out, again := random[float32](r, len(want)), random[float32](r, len(want))
			newConv(tl, s, filter, bias).run(1, out, x)
			assertClose(t, want, out, len(filter)/s.Out)
			newConv(tl, s, filter, bias).run(3, again, x)
			require.Equal(t, out, again, "%s, %+v", tl.name, s)
		}
	}
}

// Without inputs only the bias is left.
func TestNoChannels(t *testing.T) {
	for _, pad := range []int{0, 1} {
		for _, bias := range [][]float32{{5}, {5, 6, 7, 8, 9}} {
			s := Shape{N: 2, H: 6, W: 40, Out: len(bias), KH: 3, KW: 3, OH: 4 + 2*pad, OW: 38 + 2*pad, PadH: pad, PadW: pad, Group: 1, StrideH: 1, StrideW: 1, DilationH: 1, DilationW: 1}
			for _, tl := range tiles32 {
				size := s.OH * s.OW
				out := random[float32](rand.New(rand.NewSource(1)), 2*len(bias)*size)
				newConv(tl, s, nil, bias).run(3, out, nil)
				for i, v := range out {
					require.Equal(t, bias[i/size%len(bias)], v, tl.name)
				}
			}
		}
	}
}

// A stride can be larger than anything there is memory for.
func TestLargeStride(t *testing.T) {
	for _, stride := range []int{math.MaxInt >> 8, math.MaxInt} {
		s := Shape{N: 1, C: 1, H: 2, W: 3, Out: 1, KH: 2, KW: 3, OH: 1, OW: 1, Group: 1, StrideH: stride, StrideW: stride, DilationH: 1, DilationW: 1}
		for _, tl := range tiles32 {
			for pad, want := range []float32{27, 16, 9} {
				s.PadW = pad
				out := make([]float32, 1)
				newConv(tl, s, []float32{1, 2, 3, 4, 5, 6}, nil).run(1, out, []float32{1, 1, 1, 1, 1, 2})
				require.Equal(t, []float32{want}, out, "%s, padding %d", tl.name, pad)
			}
		}
	}
}

func TestPick(t *testing.T) {
	src := []float32{1, 2, 3, 4, 5, 6, 7}
	for size := 0; size <= len(src); size++ {
		for n := 0; n < 12; n++ {
			for start := -12; start < 12; start++ {
				for _, stride := range []int{1, 2, 3, 4, 5, 9, math.MaxInt / 16} {
					want, got := make([]float32, n), random[float32](rand.New(rand.NewSource(1)), n)
					for i := range want {
						if at := start + i*stride; at >= 0 && at < size {
							want[i] = src[at]
						}
					}
					pick(got, src[:size], start, stride)
					require.Equal(t, want, got, "%d elements from %d, every %d of %d", n, start, stride, size)
				}
			}
		}
	}
}

func BenchmarkConv(b *testing.B) {
	for _, s := range []Shape{
		{N: 1, C: 736, H: 1, W: 50, Out: 224, KH: 1, KW: 5, OH: 1, OW: 50, Group: 1, PadW: 2},
		{N: 150, C: 48, H: 1, W: 67, Out: 64, KH: 1, KW: 1, OH: 1, OW: 67, Group: 1},
		{N: 150, C: 48, H: 1, W: 67, Out: 48, KH: 1, KW: 7, OH: 1, OW: 67, Group: 48, PadW: 3},
		{N: 1, C: 64, H: 56, W: 56, Out: 64, KH: 3, KW: 3, OH: 56, OW: 56, Group: 1, PadH: 1, PadW: 1},
	} {
		s.StrideH, s.StrideW, s.DilationH, s.DilationW = 1, 1, 1, 1
		r := rand.New(rand.NewSource(1))
		filter := random[float32](r, s.Out*s.C/s.Group*s.KH*s.KW)
		x, out := random[float32](r, s.N*s.C*s.H*s.W), make([]float32, s.N*s.Out*s.OH*s.OW)
		for _, tl := range tiles32 {
			c := newConv(tl, s, filter, nil)
			b.Run(fmt.Sprintf("%dx%dx%dx%d_%dx%d_%d/%s", s.N, s.C, s.H, s.W, s.KH, s.KW, s.Out, tl.name), func(b *testing.B) {
				for i := 0; i < b.N; i++ {
					c.run(1, out, x)
				}
				b.ReportMetric(float64(b.N)*float64(len(out))*float64(len(filter)/s.Out)/b.Elapsed().Seconds()/1e9, "GMAC/s")
			})
		}
	}
}

func TestMulRows(t *testing.T) {
	r := rand.New(rand.NewSource(1))
	for i := 0; i < 300; i++ {
		m, k, n := 1+r.Intn(6), r.Intn(200), 1+r.Intn(60)
		a, w := random[float64](r, m*k), random[float64](r, k*n)
		for i := range a {
			a[i] = float64(r.Intn(19) - 9)
		}
		for i := range w {
			w[i] = float64(r.Intn(19) - 9)
		}
		a32, w32 := make([]float32, len(a)), make([]float32, len(w))
		for i, v := range a {
			a32[i] = float32(v)
		}
		for i, v := range w {
			w32[i] = float32(v)
		}
		want, want32 := make([]float64, m*n), make([]float32, m*n)
		for i := range want {
			for j := 0; j < k; j++ {
				want[i] += a[i/n*k+j] * w[j*n+i%n]
			}
			want32[i] = float32(want[i])
		}
		// Whatever is in the result before
		out, out32 := random[float64](r, m*n), random[float32](r, m*n)
		MulRows(1+r.Intn(3), out, a, w, k, n)
		require.Equal(t, want, out)
		MulRows(1+r.Intn(3), out32, a32, w32, k, n)
		require.Equal(t, want32, out32)
	}
	const m, k, n = 3, 700, 501
	a, w := random[float32](r, m*k), random[float32](r, k*n)
	want, out := make([]float32, m*n), make([]float32, m*n)
	MulRows(1, want, a, w, k, n)
	for threads := 2; threads < 5; threads++ {
		MulRows(threads, out, a, w, k, n)
		require.Equal(t, want, out)
	}
}
