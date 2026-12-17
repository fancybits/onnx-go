package gorgonnx

import (
	"math/rand"
	"testing"

	"github.com/owulveryck/onnx-go/internal/onnx/ir"
	"github.com/stretchr/testify/assert"
	"gorgonia.org/tensor"
)

// The number of threads can change between runs, belongs to one graph, and makes
// no difference to the result.
func TestSetThreads(t *testing.T) {
	const channels, length = 24, 5000
	r := rand.New(rand.NewSource(1))
	random := func(n int) []float32 {
		x := make([]float32, n)
		for i := range x {
			x[i] = r.Float32()*4 - 2
		}
		return x
	}
	build := func() (*Graph, func() []float32) {
		r.Seed(1)
		g, m := graphModel(t, []int64{1, channels, length},
			[]*ir.TensorProto{
				floatInit("w", []int64{channels, channels, 3}, random(channels*channels*3)...),
				floatInit("d", []int64{channels, 1, 5}, random(channels*5)...),
				floatInit("b", []int64{channels, 1}, random(channels)...),
				floatInit("m", []int64{length, 16}, random(length*16)...),
			},
			[]string{"y"},
			opNode("Conv", []string{"x", "w"}, []string{"c"}, intsAttr("pads", 1, 1)),
			opNode("Conv", []string{"c", "d"}, []string{"e"}, intsAttr("pads", 2, 2), intAttr("group", channels)),
			opNode("Mul", []string{"e", "b"}, []string{"s"}),
			opNode("Erf", []string{"s"}, []string{"f"}),
			opNode("Add", []string{"f", "c"}, []string{"a"}),
			opNode("LeakyRelu", []string{"a"}, []string{"l"}),
			opNode("MatMul", []string{"l", "m"}, []string{"y"}),
		)
		x := random(channels * length)
		return g, func() []float32 {
			out := runFloats(t, g, m, tensor.Shape{1, channels, length}, x...)[0]
			return append([]float32(nil), out.Data().([]float32)...)
		}
	}
	g, run := build()
	other, _ := build()
	want := run()
	for _, n := range []int{4, 2, 100, 0, -3, 1} {
		g.SetThreads(n)
		assert.Equal(t, want, run(), "%d threads", n)
		assert.Equal(t, 1, other.threads.count())
	}
}
