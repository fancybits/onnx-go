package gorgonnx

import (
	"testing"

	"github.com/owulveryck/onnx-go/internal/onnx/ir"
	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
	"gorgonia.org/tensor"
)

// expandBoolModel expands a bool graph input to a larger shape via an
// initializer target shape, so the data operand cannot take the constant
// fast path and must go symbolic.
func expandBoolModel() *ir.ModelProto {
	return g2model(&ir.GraphProto{
		Name:  "expand_bool",
		Input: []*ir.ValueInfoProto{provenanceValueInfo("x", ir.TensorProto_BOOL, 1)},
		Initializer: []*ir.TensorProto{
			{Name: "newshape", DataType: int32(ir.TensorProto_INT64), Dims: []int64{1}, Int64Data: []int64{3}},
		},
		Node: []*ir.NodeProto{
			{OpType: "Expand", Input: []string{"x", "newshape"}, Output: []string{"expanded"}},
		},
		Output: []*ir.ValueInfoProto{provenanceValueInfo("expanded", ir.TensorProto_BOOL, 3)},
	})
}

// Gorgonia's Broadcast only works for numbers.
func TestExpandRuntimeBool(t *testing.T) {
	backend, model := buildProvenanceModel(t, expandBoolModel())
	for _, v := range []bool{true, false} {
		require.NoError(t, model.SetInput(0, tensor.New(
			tensor.WithShape(1), tensor.WithBacking([]bool{v}))))
		require.NoError(t, backend.Run())
		outs, err := model.GetOutputTensors()
		require.NoError(t, err)
		require.Len(t, outs, 1)
		assert.Equal(t, []bool{v, v, v}, outs[0].Data())
	}
}

// The same with constants only, which are folded.
func TestExpandConstantBoolStillWorks(t *testing.T) {
	m := g2model(&ir.GraphProto{
		Name: "expand_bool_const",
		Initializer: []*ir.TensorProto{
			{Name: "x", DataType: int32(ir.TensorProto_BOOL), Dims: []int64{1}, Int32Data: []int32{1}},
			{Name: "newshape", DataType: int32(ir.TensorProto_INT64), Dims: []int64{1}, Int64Data: []int64{3}},
		},
		Node: []*ir.NodeProto{
			{OpType: "Expand", Input: []string{"x", "newshape"}, Output: []string{"expanded"}},
		},
		Output: []*ir.ValueInfoProto{provenanceValueInfo("expanded", ir.TensorProto_BOOL, 3)},
	})

	backend, model := buildProvenanceModel(t, m)
	require.NoError(t, backend.Run())

	outs, err := model.GetOutputTensors()
	require.NoError(t, err)
	require.Len(t, outs, 1)
	assert.Equal(t, []bool{true, true, true}, outs[0].Data())
}
