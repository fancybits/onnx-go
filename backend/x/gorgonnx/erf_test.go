package gorgonnx

import (
	"math"
	"testing"

	"github.com/owulveryck/onnx-go/internal/onnx/ir"
	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
	"gorgonia.org/tensor"
)

func TestErf(t *testing.T) {
	g, m := graphModel(t, []int64{2, 3}, nil, []string{"y"}, opNode("Erf", []string{"x"}, []string{"y"}))
	inf, nan := float32(math.Inf(1)), float32(math.NaN())
	// The second run writes into the memory of the first.
	for _, tc := range []struct{ x, want []float32 }{
		{[]float32{0.25, 0.5, -0.5, 1, 2, -3}, []float32{0.27632639, 0.5204999, -0.5204999, 0.8427008, 0.9953223, -0.9999779}},
		{[]float32{inf, -inf, nan, 10, -10, 1e-20}, []float32{1, -1, nan, 1, -1, 1.1283792e-20}},
	} {
		out := runFloats(t, g, m, tensor.Shape{2, 3}, tc.x...)[0]
		assert.Equal(t, tensor.Shape{2, 3}, out.Shape())
		for i, got := range out.Data().([]float32) {
			if tc.want[i] != tc.want[i] {
				assert.True(t, got != got, "erf(%v) = %v", tc.x[i], got)
				continue
			}
			assert.InEpsilon(t, tc.want[i], got, 1e-6, "erf(%v)", tc.x[i])
		}
	}
}

// GELU as PyTorch exports it. x is read twice, so Erf must leave it alone.
func TestErfGELU(t *testing.T) {
	g, m := graphModel(t, []int64{4},
		[]*ir.TensorProto{floatInit("sqrt2", nil, math.Sqrt2), floatInit("one", nil, 1), floatInit("half", nil, 0.5)},
		[]string{"y"},
		opNode("Div", []string{"x", "sqrt2"}, []string{"a"}),
		opNode("Erf", []string{"a"}, []string{"b"}),
		opNode("Add", []string{"b", "one"}, []string{"c"}),
		opNode("Mul", []string{"x", "c"}, []string{"d"}),
		opNode("Mul", []string{"d", "half"}, []string{"y"}))
	for i := 0; i < 2; i++ {
		out := runFloats(t, g, m, tensor.Shape{4}, -1, 0, 1, 2)[0]
		require.InDeltaSlice(t, []float32{-0.15865526, 0, 0.8413447, 1.9544997}, out.Data(), 1e-6)
	}
}

func TestErfRefusesIntegers(t *testing.T) {
	x := tensor.New(tensor.WithShape(2), tensor.WithBacking([]int64{1, 2}))
	assert.Error(t, fillErf(1, x, x))
}
