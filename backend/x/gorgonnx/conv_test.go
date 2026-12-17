package gorgonnx

import (
	"testing"

	"github.com/owulveryck/onnx-go/internal/onnx/ir"
	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
	"gorgonia.org/tensor"
)

// The weights of a Conv or MatMul are prepared once if they are constant. That
// must not outlive a run if they are not, nor mix up nodes that look the same.
func TestPreparedWeights(t *testing.T) {
	g, m := graphModel(t, []int64{1, 1, 3},
		[]*ir.TensorProto{
			floatInit("w1", []int64{1, 1, 1}, 2), floatInit("w2", []int64{1, 1, 1}, 3), floatInit("b", []int64{1}, 100),
			floatInit("m1", []int64{3, 1}, 1, 1, 1), floatInit("m2", []int64{3, 1}, 1, 0, 0),
		},
		[]string{"c1", "c2", "c3", "c4", "p1", "p2", "p3"},
		opNode("Conv", []string{"x", "w1"}, []string{"c1"}),
		opNode("Conv", []string{"x", "w2"}, []string{"c2"}),
		opNode("Conv", []string{"x", "w1", "b"}, []string{"c3"}),
		// The same parameters again, with a filter that changes.
		opNode("Conv", []string{"x", "x"}, []string{"c4"}),
		opNode("MatMul", []string{"x", "m1"}, []string{"p1"}),
		opNode("MatMul", []string{"x", "m2"}, []string{"p2"}),
		opNode("MatMul", []string{"x", "m1"}, []string{"p3"}),
	)
	for _, x := range [][]float32{{1, 2, 3}, {4, 5, 7}, {-1, 0, 2}} {
		outs := runFloats(t, g, m, tensor.Shape{1, 1, 3}, x...)
		sum := x[0] + x[1] + x[2]
		for i, want := range [][]float32{
			{2 * x[0], 2 * x[1], 2 * x[2]},
			{3 * x[0], 3 * x[1], 3 * x[2]},
			{2*x[0] + 100, 2*x[1] + 100, 2*x[2] + 100},
			{x[0]*x[0] + x[1]*x[1] + x[2]*x[2]},
			{sum}, {x[0]}, {sum},
		} {
			assert.Equal(t, want, outs[i].Data(), "output %d for %v", i, x)
		}
	}
}

func TestConvRefusesWrongShapes(t *testing.T) {
	for name, tc := range map[string]struct {
		filter []int64
		bias   []int64
		attrs  []*ir.AttributeProto
	}{
		"channels":      {filter: []int64{1, 3, 1}},
		"bias":          {filter: []int64{1, 2, 1}, bias: []int64{2}},
		"group":         {filter: []int64{3, 1, 1}, attrs: []*ir.AttributeProto{intAttr("group", 2)}},
		"filter length": {filter: []int64{1, 2, 5}},
	} {
		t.Run(name, func(t *testing.T) {
			size := func(dims []int64) []float32 {
				n := int64(1)
				for _, d := range dims {
					n *= d
				}
				return make([]float32, n)
			}
			in := []string{"x", "w"}
			inits := []*ir.TensorProto{floatInit("w", tc.filter, size(tc.filter)...)}
			if tc.bias != nil {
				in = append(in, "b")
				inits = append(inits, floatInit("b", tc.bias, size(tc.bias)...))
			}
			g, m := graphModel(t, []int64{1, 2, 4}, inits, []string{"y"}, opNode("Conv", in, []string{"y"}, tc.attrs...))
			require.NoError(t, m.SetInput(0, tensor.New(tensor.WithShape(1, 2, 4), tensor.Of(tensor.Float32))))
			require.Error(t, g.Run())
		})
	}
}
