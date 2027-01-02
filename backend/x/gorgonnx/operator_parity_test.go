package gorgonnx

import (
	"testing"

	"github.com/owulveryck/onnx-go"
	"github.com/owulveryck/onnx-go/internal/onnx/ir"
	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
	"gorgonia.org/tensor"
)

func intAttr(name string, v int64) *ir.AttributeProto {
	return &ir.AttributeProto{Name: name, Type: ir.AttributeProto_INT, I: v}
}

func intsAttr(name string, v ...int64) *ir.AttributeProto {
	return &ir.AttributeProto{Name: name, Type: ir.AttributeProto_INTS, Ints: v}
}

// singleOpModel decodes a model holding one node. Input x is a graph input of
// the given shape and the initializers follow it in order.
func singleOpModel(t *testing.T, opset int64, op string, shape []int64, inits []*ir.TensorProto, attrs ...*ir.AttributeProto) (*Graph, *onnx.Model) {
	t.Helper()
	node := &ir.NodeProto{OpType: op, Input: []string{"x"}, Output: []string{"y"}, Attribute: attrs}
	for _, init := range inits {
		node.Input = append(node.Input, init.Name)
	}
	return buildProvenanceModel(t, &ir.ModelProto{
		IrVersion:   8,
		OpsetImport: []*ir.OperatorSetIdProto{{Version: opset}},
		Graph: &ir.GraphProto{
			Name:        op,
			Input:       []*ir.ValueInfoProto{provenanceValueInfo("x", ir.TensorProto_FLOAT, shape...)},
			Initializer: inits,
			Node:        []*ir.NodeProto{node},
			Output:      []*ir.ValueInfoProto{{Name: "y"}},
		},
	})
}

// runRange runs the model on x = 0, 1, 2, ...
func runRange(t *testing.T, g *Graph, m *onnx.Model, shape ...int) tensor.Tensor {
	t.Helper()
	require.NoError(t, m.SetInput(0, tensor.New(tensor.WithShape(shape...),
		tensor.WithBacking(tensor.Range(tensor.Float32, 0, tensor.Shape(shape).TotalSize())))))
	require.NoError(t, g.Run())
	outs, err := m.GetOutputTensors()
	require.NoError(t, err)
	require.Len(t, outs, 1)
	return outs[0]
}

func TestSoftmaxAxis(t *testing.T) {
	// Along an axis where consecutive elements differ by d, a pair is
	// normalized to 1/(1+e^d) and its complement.
	const (
		lo1, hi1 = 0.26894142, 0.73105858 // d = 1
		lo2, hi2 = 0.11920292, 0.88079708 // d = 2
		lo4, hi4 = 0.01798621, 0.98201379 // d = 4
	)
	along0 := []float32{lo4, lo4, lo4, lo4, hi4, hi4, hi4, hi4}
	along1 := []float32{lo2, lo2, hi2, hi2, lo2, lo2, hi2, hi2}
	along2 := []float32{lo1, hi1, lo1, hi1, lo1, hi1, lo1, hi1}
	// Dimensions 1 and 2 normalized together: softmax of 0, 1, 2, 3.
	from1 := []float32{0.0320586, 0.08714432, 0.23688282, 0.64391426, 0.0320586, 0.08714432, 0.23688282, 0.64391426}

	axis := func(v int64) []*ir.AttributeProto { return []*ir.AttributeProto{intAttr("axis", v)} }
	for _, tc := range []struct {
		name  string
		opset int64
		attrs []*ir.AttributeProto
		want  []float32
	}{
		{"opset 15 axis -1", 15, axis(-1), along2},
		{"opset 15 axis 2", 15, axis(2), along2},
		{"opset 15 default", 15, nil, along2},
		{"opset 15 axis 1", 15, axis(1), along1},
		{"opset 15 axis -2", 15, axis(-2), along1},
		{"opset 13 axis 0", 13, axis(0), along0},
		{"opset 11 axis 1", 11, axis(1), from1},
		{"opset 11 default", 11, nil, from1},
		{"opset 11 axis -1", 11, axis(-1), along2},
	} {
		t.Run(tc.name, func(t *testing.T) {
			g, m := singleOpModel(t, tc.opset, "Softmax", []int64{2, 2, 2}, nil, tc.attrs...)
			out := runRange(t, g, m, 2, 2, 2)
			assert.Equal(t, tensor.Shape{2, 2, 2}, out.Shape())
			assert.InDeltaSlice(t, tc.want, out.Data(), 1e-6)
		})
	}

	// A matrix used to be normalized over its rows whatever the axis.
	t.Run("matrix axis 0", func(t *testing.T) {
		g, m := singleOpModel(t, 15, "Softmax", []int64{2, 2}, nil, intAttr("axis", 0))
		assert.InDeltaSlice(t, []float32{lo2, lo2, hi2, hi2}, runRange(t, g, m, 2, 2).Data(), 1e-6)
	})

	t.Run("axis out of range", func(t *testing.T) {
		g, m := singleOpModel(t, 15, "Softmax", []int64{2, 2}, nil, intAttr("axis", 2))
		require.NoError(t, m.SetInput(0, tensor.New(tensor.WithShape(2, 2), tensor.Of(tensor.Float32))))
		assert.Error(t, g.Run())
	})
}

func TestShapeStartEnd(t *testing.T) {
	for _, tc := range []struct {
		name  string
		attrs []*ir.AttributeProto
		want  []int64
	}{
		{"all", nil, []int64{2, 3, 4}},
		{"start", []*ir.AttributeProto{intAttr("start", 1)}, []int64{3, 4}},
		{"negative start", []*ir.AttributeProto{intAttr("start", -1)}, []int64{4}},
		{"end", []*ir.AttributeProto{intAttr("end", 1)}, []int64{2}},
		{"negative end", []*ir.AttributeProto{intAttr("end", -1)}, []int64{2, 3}},
		{"both", []*ir.AttributeProto{intAttr("start", 1), intAttr("end", 2)}, []int64{3}},
		{"clamped", []*ir.AttributeProto{intAttr("start", -9), intAttr("end", 9)}, []int64{2, 3, 4}},
	} {
		t.Run(tc.name, func(t *testing.T) {
			g, m := singleOpModel(t, 15, "Shape", []int64{2, 3, 4}, nil, tc.attrs...)
			assert.Equal(t, tc.want, runRange(t, g, m, 2, 3, 4).Data())
		})
	}

	t.Run("empty", func(t *testing.T) {
		g, m := singleOpModel(t, 15, "Shape", []int64{2, 3}, nil, intAttr("start", 2))
		assert.Equal(t, tensor.Shape{0}, runRange(t, g, m, 2, 3).Shape())
	})
}

func TestMaxPoolPads(t *testing.T) {
	// x is [[0 1 2] [3 4 5] [6 7 8]]; pads are [top, left, bottom, right].
	for _, tc := range []struct {
		name  string
		pads  []int64
		shape tensor.Shape
		want  []float32
	}{
		{"height", []int64{1, 0, 1, 0}, tensor.Shape{1, 1, 4, 2}, []float32{1, 2, 4, 5, 7, 8, 7, 8}},
		{"width", []int64{0, 1, 0, 1}, tensor.Shape{1, 1, 2, 4}, []float32{3, 4, 5, 5, 6, 7, 8, 8}},
		{"top", []int64{1, 0, 0, 0}, tensor.Shape{1, 1, 3, 2}, []float32{1, 2, 4, 5, 7, 8}},
		{"left", []int64{0, 1, 0, 0}, tensor.Shape{1, 1, 2, 3}, []float32{3, 4, 5, 6, 7, 8}},
		{"bottom", []int64{0, 0, 1, 0}, tensor.Shape{1, 1, 3, 2}, []float32{4, 5, 7, 8, 7, 8}},
		{"right", []int64{0, 0, 0, 1}, tensor.Shape{1, 1, 2, 3}, []float32{4, 5, 5, 7, 8, 8}},
	} {
		t.Run(tc.name, func(t *testing.T) {
			g, m := singleOpModel(t, 15, "MaxPool", []int64{1, 1, 3, 3}, nil,
				intsAttr("kernel_shape", 2, 2), intsAttr("pads", tc.pads...))
			out := runRange(t, g, m, 1, 1, 3, 3)
			assert.Equal(t, tc.shape, out.Shape())
			assert.Equal(t, tc.want, out.Data())
		})
	}
}

// The bias is an initializer here, so running twice also checks that the first
// run did not accumulate its result into the model's weights.
func TestGemmConstantBias(t *testing.T) {
	identity := &ir.TensorProto{Name: "b", DataType: int32(ir.TensorProto_FLOAT), Dims: []int64{2, 2}, FloatData: []float32{1, 0, 0, 1}}
	for _, tc := range []struct {
		name string
		dims []int64
		bias []float32
		want []float32 // x = [[0 1] [2 3]] plus the bias
	}{
		{"scalar", nil, []float32{10}, []float32{10, 11, 12, 13}},
		{"one element", []int64{1}, []float32{10}, []float32{10, 11, 12, 13}},
		{"per column", []int64{2}, []float32{10, 20}, []float32{10, 21, 12, 23}},
		{"one row", []int64{1, 2}, []float32{10, 20}, []float32{10, 21, 12, 23}},
		{"one column", []int64{2, 1}, []float32{10, 20}, []float32{10, 11, 22, 23}},
		{"full", []int64{2, 2}, []float32{10, 20, 30, 40}, []float32{10, 21, 32, 43}},
	} {
		t.Run(tc.name, func(t *testing.T) {
			bias := &ir.TensorProto{Name: "c", DataType: int32(ir.TensorProto_FLOAT), Dims: tc.dims, FloatData: tc.bias}
			g, m := singleOpModel(t, 13, "Gemm", []int64{2, 2}, []*ir.TensorProto{identity, bias})
			for run := 0; run < 2; run++ {
				assert.Equal(t, tc.want, runRange(t, g, m, 2, 2).Data(), "run %d", run)
			}
		})
	}
}

// Before opset 10 the bounds are attributes.
func TestSliceAttributes(t *testing.T) {
	g, m := singleOpModel(t, 9, "Slice", []int64{3, 4}, nil,
		intsAttr("starts", 1, -3), intsAttr("ends", 1000, -1), intsAttr("axes", 0, 1))
	out := runRange(t, g, m, 3, 4)
	assert.Equal(t, tensor.Shape{2, 2}, out.Shape())
	assert.Equal(t, []float32{5, 6, 9, 10}, out.Data())

	g, m = singleOpModel(t, 9, "Slice", []int64{3, 4}, nil, intsAttr("starts", 2), intsAttr("ends", 3))
	assert.Equal(t, []float32{8, 9, 10, 11}, runRange(t, g, m, 3, 4).Data())
}

func TestSliceDifferentLengths(t *testing.T) {
	g, m := singleOpModel(t, 9, "Slice", []int64{3, 4}, nil, intsAttr("starts", 1, 1), intsAttr("ends", 2))
	require.NoError(t, m.SetInput(0, tensor.New(tensor.WithShape(3, 4), tensor.Of(tensor.Float32))))
	assert.Error(t, g.Run())
}

func TestSoftmaxWithoutElements(t *testing.T) {
	g, m := singleOpModel(t, 13, "Softmax", []int64{2, 0}, nil)
	require.NoError(t, m.SetInput(0, tensor.New(tensor.WithShape(2, 0), tensor.Of(tensor.Float32))))
	require.NoError(t, g.Run())
	outs, err := m.GetOutputTensors()
	require.NoError(t, err)
	assert.Equal(t, tensor.Shape{2, 0}, outs[0].Shape())
}

// The shape of a scalar is an empty list.
func TestReshapeToScalar(t *testing.T) {
	g, m := singleOpModel(t, 13, "Reshape", []int64{1, 1}, []*ir.TensorProto{{Name: "shape", DataType: int32(ir.TensorProto_INT64), Dims: []int64{0}}})
	require.NoError(t, m.SetInput(0, tensor.New(tensor.WithShape(1, 1), tensor.WithBacking([]float32{7}))))
	require.NoError(t, g.Run())
	outs, err := m.GetOutputTensors()
	require.NoError(t, err)
	assert.Empty(t, outs[0].Shape())
	assert.Equal(t, float32(7), outs[0].Data())
}
