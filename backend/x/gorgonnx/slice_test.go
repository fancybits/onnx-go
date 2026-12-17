package gorgonnx

import (
	"fmt"
	"math/rand"
	"testing"

	"github.com/owulveryck/onnx-go/internal/onnx/ir"
	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
	"gorgonia.org/tensor"
)

// Gorgonia's own slice op only looks at the lowest byte of where a slice starts
// and ends to tell two of them apart.
func TestSlicesFarApartStayApart(t *testing.T) {
	x := make([]float32, 600)
	for i := range x {
		x[i] = float32(i)
	}
	g, m := graphModel(t, []int64{600},
		[]*ir.TensorProto{intInit("s1", 0), intInit("e1", 300), intInit("s2", 256), intInit("e2", 556)},
		[]string{"a", "b"},
		opNode("Slice", []string{"x", "s1", "e1"}, []string{"a"}),
		opNode("Slice", []string{"x", "s2", "e2"}, []string{"b"}),
	)
	outs := runFloats(t, g, m, tensor.Shape{600}, x...)
	assert.Equal(t, x[0:300], outs[0].Data())
	assert.Equal(t, x[256:556], outs[1].Data())
}

func TestSliceCopies(t *testing.T) {
	r := rand.New(rand.NewSource(1))
	for n := 0; n < 3000; n++ {
		dims := 1 + r.Intn(4)
		shape := make(tensor.Shape, dims)
		for d := range shape {
			shape[d] = 1 + r.Intn(5)
		}
		x := make([]int32, shape.TotalSize())
		for i := range x {
			x[i] = int32(i)
		}
		var starts, ends, axes, steps []int64
		picked := make([][]int, dims) // the positions wanted along each axis
		for d, size := range shape {
			for i := 0; i < size; i++ {
				picked[d] = append(picked[d], i)
			}
			if r.Intn(3) == 0 {
				continue
			}
			start, step := r.Intn(size), 1+r.Intn(3)
			end := start + r.Intn(size-start+1)
			if r.Intn(3) == 0 {
				step, end = -step, r.Intn(start+1)
			}
			picked[d] = nil
			for i := start; step > 0 && i < end || step < 0 && i > end; i += step {
				picked[d] = append(picked[d], i)
			}
			starts, ends = append(starts, int64(start)), append(ends, int64(end))
			axes, steps = append(axes, int64(d)), append(steps, int64(step))
		}
		want := []int32{0}
		for d, at := range picked {
			var next []int32
			for _, w := range want {
				for _, i := range at {
					next = append(next, w*int32(shape[d])+int32(i))
				}
			}
			want = next
		}
		name := fmt.Sprintf("%v starts %v ends %v axes %v steps %v", shape, starts, ends, axes, steps)
		out, err := doSlice(nil, tensor.New(tensor.WithShape(shape...), tensor.WithBacking(x)), starts, ends, axes, steps)
		require.NoError(t, err, name)
		if len(want) > 0 {
			require.Equal(t, want, out.Data(), name)
		} else {
			require.Zero(t, out.Shape().TotalSize(), name)
		}
	}
}
