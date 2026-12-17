package kernel

import (
	"math"
	"math/rand"
	"testing"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
)

// ulps returns how many float32 values apart a and b are.
func ulps(a, b float32) int64 {
	order := func(x float32) int64 {
		if bits := int64(math.Float32bits(x)); bits < 1<<31 {
			return bits
		} else {
			return 1<<31 - bits
		}
	}
	d := order(a) - order(b)
	if d < 0 {
		return -d
	}
	return d
}

func TestErf(t *testing.T) {
	var x []float32
	for bits := uint64(0); bits < 1<<32; bits += 4099 {
		x = append(x, math.Float32frombits(uint32(bits)))
	}
	nan, inf, zero := float32(math.NaN()), float32(math.Inf(1)), float32(0)
	x = append(x, nan, inf, -inf, zero, -zero, float32(math.Copysign(0, -1)), 0.927734375, 4, -4, 3.9)
	for _, tl := range tiles32 {
		out := make([]float32, len(x))
		tl.erf(out, x)
		for i, v := range x {
			want := float32(math.Erf(float64(v)))
			if want != want {
				require.True(t, out[i] != out[i], "%s: erf(%v) is %v", tl.name, v, out[i])
				continue
			}
			require.LessOrEqual(t, ulps(want, out[i]), int64(3), "%s: erf(%v) is %v, want %v", tl.name, v, out[i], want)
			require.Equal(t, math.Signbit(float64(v)), math.Signbit(float64(out[i])), "%s: sign of erf(%v)", tl.name, v)
		}
		// The position and what is around it make no difference.
		for n := 0; n < 40; n++ {
			part := make([]float32, n+1)
			part[n] = 7
			tl.erf(part, x[1000:1000+n])
			assert.Equal(t, out[1000:1000+n], part[:n], tl.name)
			assert.Equal(t, float32(7), part[n], "%s wrote past the end", tl.name)
		}
	}
}

func TestGelu(t *testing.T) {
	x := []float32{0, float32(math.Copysign(0, -1)), float32(math.Inf(1)), float32(math.NaN()), 1e30}
	for v := float32(-20); v < 20; v += 0.0037 {
		x = append(x, v)
	}
	for _, tl := range tiles32 {
		out := make([]float32, len(x))
		tl.gelu(out, x)
		for i, v := range x {
			want := float64(v) * math.Erfc(-float64(v)/math.Sqrt2) / 2
			if want != want {
				require.True(t, out[i] != out[i], "%s: %v gives %v", tl.name, v, out[i])
				continue
			}
			if math.IsInf(want, 0) {
				require.Equal(t, float32(want), out[i], tl.name)
				continue
			}
			// erf(...) + 1 is only as exact as a number near 1.
			require.InDelta(t, want, out[i], 3e-7*math.Max(1, math.Abs(want)), "%s: %v", tl.name, v)
		}
		for n := 0; n < 40; n++ {
			part := make([]float32, n+1)
			part[n] = 7
			tl.gelu(part, x[2000:2000+n])
			assert.Equal(t, out[2000:2000+n], part[:n], tl.name)
			assert.Equal(t, float32(7), part[n], "%s wrote past the end", tl.name)
		}
	}
}

func TestRelu(t *testing.T) {
	var x []float32
	for bits := uint64(0); bits < 1<<32; bits += 4099 {
		x = append(x, math.Float32frombits(uint32(bits)))
	}
	x = append(x, 0, float32(math.Copysign(0, -1)), float32(math.Inf(1)), float32(math.Inf(-1)), float32(math.NaN()),
		math.Float32frombits(0xffc00000), 1e-45, -1e-45)
	for _, tl := range tiles32 {
		out := make([]float32, len(x))
		tl.relu(out, x)
		for i, v := range x {
			want := v
			if v < 0 {
				want = 0
			}
			// The bits, because -0 equals 0 and NaN nothing.
			if math.Float32bits(want) != math.Float32bits(out[i]) {
				require.Fail(t, tl.name, "%x gives %x", math.Float32bits(v), math.Float32bits(out[i]))
			}
		}
		for n := 0; n < 40; n++ {
			part := make([]float32, n+1)
			part[n] = 7
			tl.relu(part, x[len(x)/2+1000:][:n])
			assert.Equal(t, out[len(x)/2+1000:][:n], part[:n], tl.name)
			assert.Equal(t, float32(7), part[n], "%s wrote past the end", tl.name)
		}
	}
}

func testBroadcast[T Float](t *testing.T, tl tile[T]) {
	r := rand.New(rand.NewSource(1))
	for i := 0; i < 2000; i++ {
		rank := r.Intn(6)
		shape, shapeA, shapeB := make([]int, rank), make([]int, rank), make([]int, rank)
		size, sizeA, sizeB := 1, 1, 1
		for d := range shape {
			n := 1 + r.Intn(4)
			if d == rank-1 && r.Intn(2) == 0 {
				n = 1 + r.Intn(60)
			}
			shape[d], shapeA[d], shapeB[d] = n, n, n
			switch r.Intn(4) {
			case 0:
				shapeA[d] = 1
			case 1:
				shapeB[d] = 1
			}
			size, sizeA, sizeB = size*n, sizeA*shapeA[d], sizeB*shapeB[d]
		}
		a, b, out := random[T](r, sizeA), random[T](r, sizeB), make([]T, size)
		op := []Binary{Add, Sub, Mul, Div}[i%4]
		broadcast(tl, 1+i%5, op, out, a, b, shape, shapeA, shapeB)
		for j, got := range out {
			atA, atB, stepA, stepB, rest := 0, 0, 1, 1, j
			for d := rank - 1; d >= 0; d-- {
				c := rest % shape[d]
				rest /= shape[d]
				if shapeA[d] > 1 {
					atA += c * stepA
				}
				if shapeB[d] > 1 {
					atB += c * stepB
				}
				stepA, stepB = stepA*shapeA[d], stepB*shapeB[d]
			}
			want := map[Binary]T{Add: a[atA] + b[atB], Sub: a[atA] - b[atB], Mul: a[atA] * b[atB], Div: a[atA] / b[atB]}[op]
			require.Equal(t, want, got, "%s: element %d of %v %c %v", tl.name, j, shapeA, op, shapeB)
		}
	}
}

func TestBroadcast(t *testing.T) {
	for _, tl := range tiles32 {
		testBroadcast(t, tl)
	}
	testBroadcast(t, tile64)
	Broadcast(4, Add, nil, nil, []float32{1}, []int{0, 2}, []int{0, 2}, []int{1, 1})
}

func BenchmarkErf(b *testing.B) {
	x, out := random[float32](rand.New(rand.NewSource(1)), 1<<14), make([]float32, 1<<14)
	for i := range x {
		x[i] *= 3
	}
	for _, tl := range tiles32 {
		b.Run(tl.name, func(b *testing.B) {
			b.SetBytes(4 << 14)
			for i := 0; i < b.N; i++ {
				tl.erf(out, x)
			}
		})
	}
}
