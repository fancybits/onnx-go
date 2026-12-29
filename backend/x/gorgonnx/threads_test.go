package gorgonnx

import (
	"math/rand"
	"runtime/debug"
	"runtime/metrics"
	"testing"

	"github.com/owulveryck/onnx-go/internal/onnx/ir"
	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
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

// Without SetThreads, a run stays on the goroutine that calls it. The libraries that
// operators can use instead of the kernels of this module start as many as there are
// cores.
func TestOneThread(t *testing.T) {
	const metric = "/sched/goroutines-created:goroutines"
	created := func() uint64 {
		sample := []metrics.Sample{{Name: metric}}
		metrics.Read(sample)
		if sample[0].Value.Kind() != metrics.KindUint64 {
			t.Skip("needs Go 1.26")
		}
		return sample[0].Value.Uint64()
	}
	created()
	defer debug.SetGCPercent(debug.SetGCPercent(-1)) // the garbage collector starts some too

	const n = 300
	weights := make([]float32, n*n)
	for i := range weights {
		weights[i] = float32(i % 7)
	}
	matrix := floatInit("w", []int64{n, n}, weights...)
	for name, tc := range map[string]struct {
		shape []int
		inits []*ir.TensorProto
		nodes []*ir.NodeProto
	}{
		"MatMul":                {[]int{n, n}, nil, []*ir.NodeProto{opNode("MatMul", []string{"x", "x"}, []string{"y"})}},
		"MatMul with a vector":  {[]int{n, n}, []*ir.TensorProto{floatInit("v", []int64{n}, weights[:n]...)}, []*ir.NodeProto{opNode("MatMul", []string{"x", "v"}, []string{"y"})}},
		"MatMul of a batch":     {[]int{8, n, n}, nil, []*ir.NodeProto{opNode("MatMul", []string{"x", "x"}, []string{"y"})}},
		"MatMul with constants": {[]int{n, n}, []*ir.TensorProto{matrix}, []*ir.NodeProto{opNode("MatMul", []string{"x", "w"}, []string{"y"})}},
		"Gemm": {[]int{n, n}, []*ir.TensorProto{matrix, floatInit("b", []int64{1}, 1)},
			[]*ir.NodeProto{opNode("Gemm", []string{"x", "w", "b"}, []string{"y"})}},
		"Conv": {[]int{1, 64, 1000}, []*ir.TensorProto{floatInit("f", []int64{64, 64, 3}, weights[:64*64*3]...)},
			[]*ir.NodeProto{opNode("Conv", []string{"x", "f"}, []string{"y"})}},
		"MaxPool":           {[]int{4, 16, 64, 64}, nil, []*ir.NodeProto{opNode("MaxPool", []string{"x"}, []string{"y"}, intsAttr("kernel_shape", 2, 2))}},
		"GlobalAveragePool": {[]int{4, 16, 64, 64}, nil, []*ir.NodeProto{opNode("GlobalAveragePool", []string{"x"}, []string{"y"})}},
		"GlobalMaxPool":     {[]int{4, 16, 64, 64}, nil, []*ir.NodeProto{opNode("GlobalMaxPool", []string{"x"}, []string{"y"})}},
		"Softmax":           {[]int{4, 16, 64, 64}, nil, []*ir.NodeProto{opNode("Softmax", []string{"x"}, []string{"y"})}},
		"Relu":              {[]int{4, 16, 64, 64}, nil, []*ir.NodeProto{opNode("Relu", []string{"x"}, []string{"y"})}},
		"Sigmoid":           {[]int{4, 16, 64, 64}, nil, []*ir.NodeProto{opNode("Sigmoid", []string{"x"}, []string{"y"})}},
		"Add":               {[]int{4, 16, 64, 64}, nil, []*ir.NodeProto{opNode("Add", []string{"x", "x"}, []string{"y"})}},
		"ReduceMean":        {[]int{4, 16, 64, 64}, nil, []*ir.NodeProto{opNode("ReduceMean", []string{"x"}, []string{"y"}, intsAttr("axes", 1))}},
		"Transpose":         {[]int{4, 16, 64, 64}, nil, []*ir.NodeProto{opNode("Transpose", []string{"x"}, []string{"y"}, intsAttr("perm", 0, 2, 3, 1))}},
	} {
		t.Run(name, func(t *testing.T) {
			dims := make([]int64, len(tc.shape))
			for i, d := range tc.shape {
				dims[i] = int64(d)
			}
			g, m := graphModel(t, dims, tc.inits, []string{"y"}, tc.nodes...)
			require.NoError(t, m.SetInput(0, tensor.New(tensor.WithShape(tc.shape...), tensor.Of(tensor.Float32))))
			before := created()
			require.NoError(t, g.Run())
			require.NoError(t, g.Run())
			assert.Equal(t, before, created(), "goroutines started")
		})
	}
}
