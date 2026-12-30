package gorgonnx

import (
	"math/rand"
	"testing"

	"gorgonia.org/tensor"
)

func TestGlobalAverage(t *testing.T) {
	r := rand.New(rand.NewSource(1))
	for i := 0; i < 1000; i++ {
		dt := []tensor.Dtype{tensor.Float32, tensor.Float64}[i%2]
		shape := randomShape(r, 2+r.Intn(4))
		x := smallInts(r, dt, shape...)
		for d := range shape {
			if d >= 2 || d == len(shape)-1 {
				shape[d] = 1
			}
		}
		want := newDense(shape, dt)
		results := tensor.Shape(shape).TotalSize()
		n := x.Shape().TotalSize() / results
		for i := 0; i < results; i++ {
			var sum float64
			for j := 0; j < n; j++ {
				sum += float(x, i*n+j)
			}
			if dt == tensor.Float32 {
				want.Set(i, float32(sum)/float32(n))
			} else {
				want.Set(i, sum/float64(n))
			}
		}
		n2 := threads(1 + r.Intn(3))
		checkOp(t, &globalAverageOp{threads: &n2}, want, x)
	}
}
