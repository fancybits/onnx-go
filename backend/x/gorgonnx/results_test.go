package gorgonnx

import (
	"testing"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
	"gorgonia.org/tensor"
)

// Only what nothing else consumes used to be returned: such an output was nil,
// or the first run's value if it was an alias of the input.
func TestOutputThatIsAlsoAnInput(t *testing.T) {
	g, m := graphModel(t, []int64{2}, nil, []string{"same", "neg", "alias", "abs"},
		opNode("Identity", []string{"x"}, []string{"same"}),
		opNode("Neg", []string{"same"}, []string{"neg"}),
		opNode("Identity", []string{"neg"}, []string{"alias"}),
		opNode("Abs", []string{"neg"}, []string{"abs"}))
	for _, x := range [][]float32{{1, 2}, {3, 4}, {5, 6}} {
		outs := runFloats(t, g, m, tensor.Shape{2}, x...)
		neg := []float32{-x[0], -x[1]}
		for i, want := range [][]float32{x, neg, neg, x} {
			assert.Equal(t, want, outs[i].Data(), "output %d", i)
		}
	}
}

func TestRunFailsAgainAfterFailedBuild(t *testing.T) {
	g, m := graphModel(t, []int64{2}, nil, []string{"y"},
		opNode("Neg", []string{"x"}, []string{"a"}),
		opNode("Softmax", []string{"a"}, []string{"y"}, intAttr("axis", 5)))
	require.NoError(t, m.SetInput(0, tensor.New(tensor.WithShape(2), tensor.Of(tensor.Float32))))
	assert.Error(t, g.Run())
	assert.Error(t, g.Run())
}
