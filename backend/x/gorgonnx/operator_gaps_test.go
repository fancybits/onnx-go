package gorgonnx

import (
	"math"
	"testing"

	"github.com/owulveryck/onnx-go"
	"github.com/owulveryck/onnx-go/internal/onnx/ir"
	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
	"gorgonia.org/tensor"
)

func floatInit(name string, dims []int64, v ...float32) *ir.TensorProto {
	return &ir.TensorProto{Name: name, DataType: int32(ir.TensorProto_FLOAT), Dims: dims, FloatData: v}
}

func intInit(name string, v ...int64) *ir.TensorProto {
	return &ir.TensorProto{Name: name, DataType: int32(ir.TensorProto_INT64), Dims: []int64{int64(len(v))}, Int64Data: v}
}

func floatAttr(name string, v float32) *ir.AttributeProto {
	return &ir.AttributeProto{Name: name, Type: ir.AttributeProto_FLOAT, F: v}
}

func stringAttr(name, v string) *ir.AttributeProto {
	return &ir.AttributeProto{Name: name, Type: ir.AttributeProto_STRING, S: []byte(v)}
}

func opNode(op string, in, out []string, attrs ...*ir.AttributeProto) *ir.NodeProto {
	return &ir.NodeProto{OpType: op, Input: in, Output: out, Attribute: attrs}
}

// graphModel decodes a model with one float input, x.
func graphModel(t *testing.T, shape []int64, inits []*ir.TensorProto, outputs []string, nodes ...*ir.NodeProto) (*Graph, *onnx.Model) {
	t.Helper()
	g := &ir.GraphProto{
		Name:        "graph",
		Input:       []*ir.ValueInfoProto{provenanceValueInfo("x", ir.TensorProto_FLOAT, shape...)},
		Initializer: inits,
		Node:        nodes,
	}
	for _, name := range outputs {
		g.Output = append(g.Output, &ir.ValueInfoProto{Name: name})
	}
	return buildProvenanceModel(t, &ir.ModelProto{
		IrVersion:   8,
		OpsetImport: []*ir.OperatorSetIdProto{{Version: 15}},
		Graph:       g,
	})
}

func runFloats(t *testing.T, g *Graph, m *onnx.Model, shape tensor.Shape, x ...float32) []tensor.Tensor {
	t.Helper()
	require.NoError(t, m.SetInput(0, tensor.New(tensor.WithShape(shape...), tensor.WithBacking(append([]float32(nil), x...)))))
	require.NoError(t, g.Run())
	outs, err := m.GetOutputTensors()
	require.NoError(t, err)
	for i, out := range outs {
		require.NotNil(t, out, "output %d", i)
	}
	return outs
}

// Each of these used to be refused, panic or come out wrong. x is 0, 1, 2, ...
func TestOperatorForms(t *testing.T) {
	for _, tc := range []struct {
		name  string
		opset int64
		op    string
		in    []int
		inits []*ir.TensorProto
		attrs []*ir.AttributeProto
		shape tensor.Shape
		want  []float32
	}{
		{"transpose without perm", 15, "Transpose", []int{2, 3}, nil, nil,
			tensor.Shape{3, 2}, []float32{0, 3, 1, 4, 2, 5}},
		{"squeeze to a scalar", 15, "Squeeze", []int{1, 1}, nil, nil,
			tensor.Shape{}, []float32{0}},
		{"slice backwards from before the start", 15, "Slice", []int{3},
			[]*ir.TensorProto{intInit("s", -9), intInit("e", -9), intInit("a", 0), intInit("t", -1)}, nil,
			tensor.Shape{1}, []float32{0}},
		{"matmul 3-D by vector", 15, "MatMul", []int{2, 2, 2},
			[]*ir.TensorProto{floatInit("w", []int64{2}, 1, 10)}, nil,
			tensor.Shape{2, 2}, []float32{10, 32, 54, 76}},
		{"matmul 4-D, both broadcast", 15, "MatMul", []int{2, 1, 1, 2},
			[]*ir.TensorProto{floatInit("w", []int64{2, 2, 1}, 1, 10, 2, 20)}, nil,
			tensor.Shape{2, 2, 1, 1}, []float32{10, 20, 32, 64}},
		{"conv 1-D", 15, "Conv", []int{1, 1, 4},
			[]*ir.TensorProto{floatInit("w", []int64{1, 1, 2}, 1, 10)}, nil,
			tensor.Shape{1, 1, 3}, []float32{10, 21, 32}},
		{"conv padded at the beginning", 15, "Conv", []int{1, 1, 3},
			[]*ir.TensorProto{floatInit("w", []int64{1, 1, 2}, 1, 10)},
			[]*ir.AttributeProto{intsAttr("pads", 1, 0)},
			tensor.Shape{1, 1, 3}, []float32{0, 10, 21}},
		{"conv SAME_LOWER", 15, "Conv", []int{1, 1, 3},
			[]*ir.TensorProto{floatInit("w", []int64{1, 1, 2}, 1, 10)},
			[]*ir.AttributeProto{stringAttr("auto_pad", "SAME_LOWER")},
			tensor.Shape{1, 1, 3}, []float32{0, 10, 21}},
		{"conv SAME_UPPER", 15, "Conv", []int{1, 1, 3},
			[]*ir.TensorProto{floatInit("w", []int64{1, 1, 2}, 1, 10)},
			[]*ir.AttributeProto{stringAttr("auto_pad", "SAME_UPPER")},
			tensor.Shape{1, 1, 3}, []float32{10, 21, 2}},
		{"conv depthwise 1x1", 15, "Conv", []int{1, 2, 1, 2},
			[]*ir.TensorProto{floatInit("w", []int64{2, 1, 1, 1}, 1, 10)},
			[]*ir.AttributeProto{intAttr("group", 2)},
			tensor.Shape{1, 2, 1, 2}, []float32{0, 1, 20, 30}},
		{"max pool 1-D", 15, "MaxPool", []int{1, 1, 4}, nil,
			[]*ir.AttributeProto{intsAttr("kernel_shape", 2), intsAttr("strides", 2)},
			tensor.Shape{1, 1, 2}, []float32{1, 3}},
		{"max pool ceil_mode", 15, "MaxPool", []int{1, 1, 5}, nil,
			[]*ir.AttributeProto{intsAttr("kernel_shape", 2), intsAttr("strides", 2), intAttr("ceil_mode", 1)},
			tensor.Shape{1, 1, 3}, []float32{1, 3, 4}},
		{"max pool dilated", 15, "MaxPool", []int{1, 1, 4}, nil,
			[]*ir.AttributeProto{intsAttr("kernel_shape", 2), intsAttr("dilations", 2)},
			tensor.Shape{1, 1, 2}, []float32{2, 3}},
		{"max pool 3-D", 15, "MaxPool", []int{1, 1, 2, 2, 2}, nil,
			[]*ir.AttributeProto{intsAttr("kernel_shape", 2, 2, 2)},
			tensor.Shape{1, 1, 1, 1, 1}, []float32{7}},
		{"batch normalization of a matrix", 15, "BatchNormalization", []int{2, 2},
			[]*ir.TensorProto{floatInit("s", []int64{2}, 1, 2), floatInit("b", []int64{2}, 0, 1),
				floatInit("m", []int64{2}, 1, 1), floatInit("v", []int64{2}, 3, 0)},
			[]*ir.AttributeProto{floatAttr("epsilon", 1)},
			tensor.Shape{2, 2}, []float32{-0.5, 1, 0.5, 5}},
		{"global average pool 3-D", 15, "GlobalAveragePool", []int{1, 2, 1, 2, 2}, nil, nil,
			tensor.Shape{1, 2, 1, 1, 1}, []float32{1.5, 5.5}},
		{"leaky relu of a scalar", 15, "LeakyRelu", []int{}, nil, nil,
			tensor.Shape{}, []float32{0}},
	} {
		t.Run(tc.name, func(t *testing.T) {
			dims := make([]int64, len(tc.in))
			for i, d := range tc.in {
				dims[i] = int64(d)
			}
			g, m := singleOpModel(t, tc.opset, tc.op, dims, tc.inits, tc.attrs...)
			x := make([]float32, tensor.Shape(tc.in).TotalSize())
			for i := range x {
				x[i] = float32(i)
			}
			out := runFloats(t, g, m, tc.in, x...)[0]
			assert.Equal(t, tc.shape, out.Shape())
			assert.InDeltaSlice(t, tc.want, out.(*tensor.Dense).Float32s(), 1e-5)
		})
	}
}

func TestSliceEmpty(t *testing.T) {
	g, m := singleOpModel(t, 15, "Slice", []int64{2, 3}, []*ir.TensorProto{intInit("s", 2), intInit("e", 1), intInit("a", 1)})
	assert.Equal(t, tensor.Shape{2, 0}, runRange(t, g, m, 2, 3).Shape())
}

func TestSizeIsScalar(t *testing.T) {
	// A scalar, which shape arithmetic has to take along with vectors of 1.
	g, m := graphModel(t, []int64{2, 3}, []*ir.TensorProto{intInit("two", 2)}, []string{"n", "y"},
		opNode("Size", []string{"x"}, []string{"n"}),
		opNode("Div", []string{"n", "two"}, []string{"half"}),
		opNode("Concat", []string{"half", "two"}, []string{"shape"}, intAttr("axis", 0)),
		opNode("Reshape", []string{"x", "shape"}, []string{"y"}))
	outs := runFloats(t, g, m, tensor.Shape{2, 3}, 0, 1, 2, 3, 4, 5)
	assert.Equal(t, tensor.ScalarShape(), outs[0].Shape())
	assert.Equal(t, int64(6), outs[0].Data())
	assert.Equal(t, tensor.Shape{3, 2}, outs[1].Shape())
}

func TestSplitSizes(t *testing.T) {
	for _, tc := range []struct {
		name  string
		opset int64
		inits []*ir.TensorProto
		attr  *ir.AttributeProto
		want  [][]float32
	}{
		{"input", 15, []*ir.TensorProto{intInit("sizes", 1, 4)}, intAttr("axis", 0), [][]float32{{0}, {1, 2, 3, 4}}},
		{"attribute", 11, nil, intsAttr("split", 4, 1), [][]float32{{0, 1, 2, 3}, {4}}},
		{"num_outputs", 18, nil, intAttr("num_outputs", 2), [][]float32{{0, 1, 2}, {3, 4}}},
	} {
		t.Run(tc.name, func(t *testing.T) {
			in := []string{"x"}
			for _, init := range tc.inits {
				in = append(in, init.Name)
			}
			g, m := buildProvenanceModel(t, &ir.ModelProto{
				IrVersion:   8,
				OpsetImport: []*ir.OperatorSetIdProto{{Version: tc.opset}},
				Graph: &ir.GraphProto{
					Input:       []*ir.ValueInfoProto{provenanceValueInfo("x", ir.TensorProto_FLOAT, 5)},
					Initializer: tc.inits,
					Node:        []*ir.NodeProto{opNode("Split", in, []string{"a", "b"}, tc.attr)},
					Output:      []*ir.ValueInfoProto{{Name: "a"}, {Name: "b"}},
				},
			})
			for i, out := range runFloats(t, g, m, tensor.Shape{5}, 0, 1, 2, 3, 4) {
				assert.Equal(t, tc.want[i], out.(*tensor.Dense).Float32s())
			}
		})
	}
}

func TestMinMaxValues(t *testing.T) {
	inf, nan := float32(math.Inf(1)), float32(math.NaN())
	x, y := []float32{inf, -inf, nan, 1, 3}, []float32{1, 1, 1, nan, 2}
	for _, tc := range []struct {
		op   string
		want []float32
	}{
		{"Min", []float32{1, -inf, nan, nan, 2}},
		{"Max", []float32{inf, 1, nan, nan, 3}},
	} {
		g, m := singleOpModel(t, 15, tc.op, []int64{5}, []*ir.TensorProto{floatInit("w", []int64{5}, y...)})
		got := runFloats(t, g, m, tensor.Shape{5}, x...)[0].Data().([]float32)
		for i := range got {
			if math.IsNaN(float64(tc.want[i])) {
				assert.True(t, math.IsNaN(float64(got[i])), "%s: element %d is %v", tc.op, i, got[i])
			} else {
				assert.Equal(t, tc.want[i], got[i], "%s: element %d", tc.op, i)
			}
		}
	}

	ints := []int64{math.MaxInt64, -5, 3}
	a, b := tensor.New(tensor.WithBacking(ints)), tensor.New(tensor.WithBacking([]int64{math.MaxInt64 - 1, 5, 3}))
	lo, err := (&minMaxOp{}).Do(a, b)
	require.NoError(t, err)
	assert.Equal(t, []int64{math.MaxInt64 - 1, -5, 3}, lo.Data())
}

func TestReluInfinity(t *testing.T) {
	g, m := singleOpModel(t, 15, "Relu", []int64{3}, nil)
	inf := float32(math.Inf(1))
	assert.Equal(t, []float32{0, inf, 2}, runFloats(t, g, m, tensor.Shape{3}, -inf, inf, 2)[0].Data())
}

// Gorgonia merges nodes whose ops hash the same, so an op's parameters have to
// be in its hash.
func TestOpsWithDifferentParametersStayApart(t *testing.T) {
	vec := func(name string, v ...float32) *ir.TensorProto { return floatInit(name, []int64{int64(len(v))}, v...) }
	for _, tc := range []struct {
		name  string
		inits []*ir.TensorProto
		a, b  *ir.NodeProto
		want  [2][]float32
	}{
		{"LeakyRelu", nil,
			opNode("LeakyRelu", []string{"x"}, []string{"a"}, floatAttr("alpha", 0.5)),
			opNode("LeakyRelu", []string{"x"}, []string{"b"}, floatAttr("alpha", 0.25)),
			[2][]float32{{-2, 1, 2, 3}, {-1, 1, 2, 3}}},
		{"BatchNormalization", []*ir.TensorProto{vec("one", 1, 1), vec("zero", 0, 0), vec("two", 2, 2)},
			opNode("BatchNormalization", []string{"x", "one", "zero", "zero", "one"}, []string{"a"}, floatAttr("epsilon", 0)),
			opNode("BatchNormalization", []string{"x", "two", "zero", "zero", "one"}, []string{"b"}, floatAttr("epsilon", 0)),
			[2][]float32{{-4, 1, 2, 3}, {-8, 2, 4, 6}}},
		{"ReverseSequence", []*ir.TensorProto{intInit("l1", 2, 1), intInit("l2", 1, 2)},
			opNode("ReverseSequence", []string{"x", "l1"}, []string{"a"}, intAttr("batch_axis", 0), intAttr("time_axis", 1)),
			opNode("ReverseSequence", []string{"x", "l2"}, []string{"b"}, intAttr("batch_axis", 0), intAttr("time_axis", 1)),
			[2][]float32{{1, -4, 2, 3}, {-4, 1, 3, 2}}},
	} {
		t.Run(tc.name, func(t *testing.T) {
			g, m := graphModel(t, []int64{2, 2}, tc.inits, []string{"a", "b"}, tc.a, tc.b)
			outs := runFloats(t, g, m, tensor.Shape{2, 2}, -4, 1, 2, 3)
			assert.InDeltaSlice(t, tc.want[0], outs[0].Data(), 1e-6)
			assert.InDeltaSlice(t, tc.want[1], outs[1].Data(), 1e-6)
		})
	}
}

// LeakyRelu used to write its result over its input, here an initializer, so
// that every run scaled it again.
func TestRunsDoNotChangeInitializers(t *testing.T) {
	g, m := graphModel(t, []int64{1}, []*ir.TensorProto{floatInit("w", []int64{2}, -8, 4)}, []string{"y"},
		opNode("LeakyRelu", []string{"w"}, []string{"a"}, floatAttr("alpha", 0.5)),
		opNode("Add", []string{"a", "x"}, []string{"y"}))
	for run := 0; run < 3; run++ {
		assert.Equal(t, []float32{-3, 5}, runFloats(t, g, m, tensor.Shape{1}, 1)[0].Data(), "run %d", run)
	}
}
