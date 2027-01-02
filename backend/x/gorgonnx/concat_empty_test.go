package gorgonnx

import (
	"testing"

	"github.com/owulveryck/onnx-go/internal/onnx/ir"
	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
	"gorgonia.org/tensor"
)

// A runtime float32[0] graph input concatenated with a float32[1] initializer must
// compute the initializer's element, not crash.
func TestConcatSymbolicWithEmptyGraphInput(t *testing.T) {
	m := g2model(&ir.GraphProto{
		Name:  "concat_empty_mixed",
		Input: []*ir.ValueInfoProto{provenanceValueInfo("x", ir.TensorProto_FLOAT, 0)},
		Initializer: []*ir.TensorProto{
			{Name: "y", DataType: int32(ir.TensorProto_FLOAT), Dims: []int64{1}, FloatData: []float32{42}},
		},
		Node: []*ir.NodeProto{
			{
				OpType: "Concat", Input: []string{"x", "y"}, Output: []string{"joined"},
				Attribute: []*ir.AttributeProto{{Name: "axis", Type: ir.AttributeProto_INT, I: 0}},
			},
		},
		Output: []*ir.ValueInfoProto{provenanceValueInfo("joined", ir.TensorProto_FLOAT, 1)},
	})

	backend, model := buildProvenanceModel(t, m)
	require.NoError(t, model.SetInput(0, tensor.New(
		tensor.WithShape(0), tensor.WithBacking([]float32{}))))

	require.NoError(t, backend.Run())
	outs, err := model.GetOutputTensors()
	require.NoError(t, err)
	require.Len(t, outs, 1)
	assert.Equal(t, []float32{42}, outs[0].Data())
}

// When every operand is empty along the concat axis, there is nothing to concatenate.
func TestConcatSymbolicAllEmpty(t *testing.T) {
	m := g2model(&ir.GraphProto{
		Name: "concat_empty_all",
		Input: []*ir.ValueInfoProto{
			provenanceValueInfo("x", ir.TensorProto_FLOAT, 0),
			provenanceValueInfo("y", ir.TensorProto_FLOAT, 0),
		},
		Node: []*ir.NodeProto{
			{
				OpType: "Concat", Input: []string{"x", "y"}, Output: []string{"joined"},
				Attribute: []*ir.AttributeProto{{Name: "axis", Type: ir.AttributeProto_INT, I: 0}},
			},
		},
		Output: []*ir.ValueInfoProto{provenanceValueInfo("joined", ir.TensorProto_FLOAT, 0)},
	})

	backend, model := buildProvenanceModel(t, m)
	require.NoError(t, model.SetInput(0, tensor.New(
		tensor.WithShape(0), tensor.WithBacking([]float32{}))))
	require.NoError(t, model.SetInput(1, tensor.New(
		tensor.WithShape(0), tensor.WithBacking([]float32{}))))

	require.NoError(t, backend.Run())
	outs, err := model.GetOutputTensors()
	require.NoError(t, err)
	require.Len(t, outs, 1)
	assert.Equal(t, 0, outs[0].Shape().TotalSize())
}

// The result of inputs without elements still has a shape.
func TestConcatEmptyShape(t *testing.T) {
	for _, constant := range []bool{false, true} {
		graph := &ir.GraphProto{
			Name: "concat_empty_shape",
			Node: []*ir.NodeProto{
				{OpType: "Concat", Input: []string{"x", "none", "x"}, Output: []string{"y"}, Attribute: []*ir.AttributeProto{intAttr("axis", -1)}},
			},
			Initializer: []*ir.TensorProto{{Name: "none", DataType: int32(ir.TensorProto_FLOAT), Dims: []int64{0}}},
			Output:      []*ir.ValueInfoProto{{Name: "y"}},
		}
		if constant {
			graph.Initializer = append(graph.Initializer, &ir.TensorProto{Name: "x", DataType: int32(ir.TensorProto_FLOAT), Dims: []int64{0, 3}})
		} else {
			graph.Input = []*ir.ValueInfoProto{provenanceValueInfo("x", ir.TensorProto_FLOAT, 0, 3)}
		}
		g, m := buildProvenanceModel(t, g2model(graph))
		if !constant {
			require.NoError(t, m.SetInput(0, tensor.New(tensor.WithShape(0, 3), tensor.Of(tensor.Float32))))
		}
		require.NoError(t, g.Run())
		outs, err := m.GetOutputTensors()
		require.NoError(t, err)
		assert.Equal(t, tensor.Shape{0, 6}, outs[0].Shape(), "constant %v", constant)
	}
}
