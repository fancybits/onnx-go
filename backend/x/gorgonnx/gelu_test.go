package gorgonnx

import (
	"math"
	"testing"

	"github.com/owulveryck/onnx-go/internal/onnx/ir"
	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
	"gorgonia.org/tensor"
)

func TestGelu(t *testing.T) {
	x := []float32{-3, -1, -0.5, 0, 0.25, 1, 2, 5}
	inits := []*ir.TensorProto{
		floatInit("sqrt2", nil, math.Sqrt2), floatInit("inv", nil, 1/math.Sqrt2),
		floatInit("one", nil, 1), floatInit("half", nil, 0.5), floatInit("two", nil, 2),
		floatInit("halves", []int64{1, 1}, 0.5),
	}
	div := opNode("Div", []string{"x", "sqrt2"}, []string{"a"})
	erf := opNode("Erf", []string{"a"}, []string{"b"})
	add := opNode("Add", []string{"b", "one"}, []string{"c"})
	mul := opNode("Mul", []string{"x", "c"}, []string{"d"})
	end := opNode("Mul", []string{"d", "half"}, []string{"y"})
	gelu := func(v float64) float64 { return v * (math.Erf(v/math.Sqrt2) + 1) / 2 }
	for _, tc := range []struct {
		name  string
		fused bool
		nodes []*ir.NodeProto
		outs  []string
		want  func(v float64) float64
	}{
		{"as exported", true, []*ir.NodeProto{div, erf, add, mul, end}, []string{"y"}, gelu},
		{"other order", true, []*ir.NodeProto{
			opNode("Mul", []string{"inv", "x"}, []string{"a"}), erf,
			opNode("Add", []string{"one", "b"}, []string{"c"}),
			opNode("Mul", []string{"half", "c"}, []string{"d"}),
			opNode("Mul", []string{"d", "x"}, []string{"y"}),
		}, []string{"y"}, gelu},
		{"result of another operator", true, []*ir.NodeProto{
			opNode("Neg", []string{"x"}, []string{"n"}),
			opNode("Div", []string{"n", "sqrt2"}, []string{"a"}), erf, add,
			opNode("Mul", []string{"n", "c"}, []string{"d"}), end,
		}, []string{"y"}, func(v float64) float64 { return gelu(-v) }},
		{"a part is an output", false, []*ir.NodeProto{div, erf, add, mul, end}, []string{"y", "b"}, gelu},
		{"a part is used again", false, []*ir.NodeProto{div, erf, add, mul,
			opNode("Mul", []string{"d", "half"}, []string{"e"}),
			opNode("Add", []string{"e", "c"}, []string{"y"}),
		}, []string{"y"}, func(v float64) float64 { return gelu(v) + math.Erf(v/math.Sqrt2) + 1 }},
		{"other factor", false, []*ir.NodeProto{div, erf, add, mul,
			opNode("Mul", []string{"d", "two"}, []string{"y"}),
		}, []string{"y"}, func(v float64) float64 { return 4 * gelu(v) }},
		{"other divisor", false, []*ir.NodeProto{
			opNode("Div", []string{"x", "two"}, []string{"a"}), erf, add, mul, end,
		}, []string{"y"}, func(v float64) float64 { return v * (math.Erf(v/2) + 1) / 2 }},
		{"divided the wrong way around", false, []*ir.NodeProto{
			opNode("Div", []string{"sqrt2", "x"}, []string{"a"}), erf, add, mul, end,
		}, []string{"y"}, func(v float64) float64 { return v * (math.Erf(math.Sqrt2/v) + 1) / 2 }},
		{"times something else", false, []*ir.NodeProto{div, erf, add,
			opNode("Neg", []string{"x"}, []string{"n"}),
			opNode("Mul", []string{"n", "c"}, []string{"d"}), end,
		}, []string{"y"}, func(v float64) float64 { return -gelu(v) }},
		{"constant with dimensions", false, []*ir.NodeProto{div, erf, add, mul,
			opNode("Mul", []string{"d", "halves"}, []string{"y"}),
		}, []string{"y"}, gelu},
	} {
		t.Run(tc.name, func(t *testing.T) {
			g, m := graphModel(t, []int64{int64(len(x))}, inits, tc.outs, tc.nodes...)
			gelus, parts := g.findGelus()
			if tc.fused {
				require.Len(t, gelus, 1)
				require.Len(t, parts, 4)
			} else {
				require.Empty(t, gelus)
			}
			for run := 0; run < 2; run++ { // the second reuses memory
				out := runFloats(t, g, m, tensor.Shape{len(x)}, x...)[0].Data().([]float32)
				for i, v := range x {
					if want := tc.want(float64(v)); want == want {
						assert.InDelta(t, want, out[i], 2e-6, "x = %v", v)
					}
				}
			}
		})
	}
}
