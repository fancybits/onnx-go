package gorgonnx

import (
	"fmt"
	"testing"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
	"gorgonia.org/gorgonia"
	"gorgonia.org/tensor"
)

// subBroadcast computes a - b through ggnBroadcast. Subtraction is not
// commutative, so swapped operands show up in the values.
func subBroadcast(aShape, bShape tensor.Shape) (tensor.Shape, []float32, error) {
	g := gorgonia.NewGraph()
	a := gorgonia.NodeFromAny(g, broadcastOperand(aShape, 100), gorgonia.WithName("a"))
	b := gorgonia.NodeFromAny(g, broadcastOperand(bShape, 0), gorgonia.WithName("b"))

	x, y, err := ggnBroadcast(a, b)
	if err != nil {
		return nil, nil, err
	}
	out, err := gorgonia.Sub(x, y)
	if err != nil {
		return nil, nil, err
	}
	vm := gorgonia.NewTapeMachine(g)
	defer vm.Close()
	if err := vm.RunAll(); err != nil {
		return nil, nil, err
	}
	return out.Shape(), out.Value().Data().([]float32), nil
}

// broadcastOperand counts up from start, so every element is distinct.
func broadcastOperand(shape tensor.Shape, start int) tensor.Tensor {
	data := make([]float32, shape.TotalSize())
	for i := range data {
		data[i] = float32(start + i)
	}
	return tensor.New(tensor.WithShape(shape...), tensor.WithBacking(data))
}

// broadcastIndex maps an output coordinate to the flat index of the element an
// operand contributes, aligning on the trailing dimension as ONNX specifies.
func broadcastIndex(coords []int, shape tensor.Shape) int {
	coords = coords[len(coords)-len(shape):]
	idx := 0
	for i, dim := range shape {
		idx *= dim
		if dim != 1 {
			idx += coords[i]
		}
	}
	return idx
}

func TestBroadcast(t *testing.T) {
	for _, tc := range []struct {
		a, b, want tensor.Shape
	}{
		// No dimension of the first operand equals the 1-D operand's. This is
		// the layer-norm scale in Keras 3.16 exports.
		{tensor.Shape{1, 1}, tensor.Shape{32}, tensor.Shape{1, 32}},
		{tensor.Shape{4, 1}, tensor.Shape{2}, tensor.Shape{4, 2}},
		{tensor.Shape{2, 4, 1}, tensor.Shape{3}, tensor.Shape{2, 4, 3}},
		// The only equal dimension is not the trailing one.
		{tensor.Shape{3, 1}, tensor.Shape{3}, tensor.Shape{3, 3}},
		// Several dimensions are equal.
		{tensor.Shape{3, 3}, tensor.Shape{3}, tensor.Shape{3, 3}},
		{tensor.Shape{3, 2, 3}, tensor.Shape{3}, tensor.Shape{3, 2, 3}},
		// Only the trailing dimension is equal.
		{tensor.Shape{2, 3}, tensor.Shape{3}, tensor.Shape{2, 3}},
		{tensor.Shape{2, 4, 5, 3}, tensor.Shape{3}, tensor.Shape{2, 4, 5, 3}},
		{tensor.Shape{2, 3}, tensor.Shape{1}, tensor.Shape{2, 3}},
		// Two vectors.
		{tensor.Shape{3}, tensor.Shape{1}, tensor.Shape{3}},
		// More dimensions than Gorgonia's Broadcast knows.
		{tensor.Shape{2, 1, 2, 1, 3}, tensor.Shape{2, 1, 4, 1}, tensor.Shape{2, 2, 2, 4, 3}},
		// Scalars.
		{tensor.Shape{2, 3}, tensor.Shape{}, tensor.Shape{2, 3}},
		// Ranks that differ by more than one.
		{tensor.Shape{2, 3, 4, 5}, tensor.Shape{4, 5}, tensor.Shape{2, 3, 4, 5}},
		{tensor.Shape{2, 3, 1, 5}, tensor.Shape{4, 1}, tensor.Shape{2, 3, 4, 5}},
	} {
		for _, shapes := range [][2]tensor.Shape{{tc.a, tc.b}, {tc.b, tc.a}} {
			a, b := shapes[0], shapes[1]
			t.Run(fmt.Sprintf("%v-%v", a, b), func(t *testing.T) {
				shape, got, err := subBroadcast(a, b)
				require.NoError(t, err)
				require.Equal(t, tc.want, shape)

				want := make([]float32, tc.want.TotalSize())
				for i := range want {
					coords := flatToCoords(i, tc.want)
					want[i] = float32(100 + broadcastIndex(coords, a) - broadcastIndex(coords, b))
				}
				assert.Equal(t, want, got)
			})
		}
	}
}

// A 1-D operand that matches only a leading dimension is not broadcastable in
// ONNX, and must not be lined up with that dimension instead.
func TestBroadcast1DIncompatible(t *testing.T) {
	_, _, err := subBroadcast(tensor.Shape{2, 3}, tensor.Shape{2})
	assert.Error(t, err)
	_, _, err = subBroadcast(tensor.Shape{2}, tensor.Shape{2, 3})
	assert.Error(t, err)
}
