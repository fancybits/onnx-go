package gorgonnx

import (
	"runtime"
	"strings"
	"testing"

	"github.com/owulveryck/onnx-go"
	"github.com/owulveryck/onnx-go/internal/onnx/ir"
	"github.com/stretchr/testify/require"
	"gorgonia.org/gorgonia"
	"gorgonia.org/tensor"
)

func dense(shape []int, backing interface{}) *tensor.Dense {
	return tensor.New(tensor.WithShape(shape...), tensor.WithBacking(backing))
}

// typedModel decodes a model with one input, x.
func typedModel(t *testing.T, dt ir.TensorProto_DataType, shape []int64, inits []*ir.TensorProto, outputs []string, nodes ...*ir.NodeProto) (*Graph, *onnx.Model) {
	t.Helper()
	g := &ir.GraphProto{Name: "graph", Input: []*ir.ValueInfoProto{provenanceValueInfo("x", dt, shape...)}, Initializer: inits, Node: nodes}
	for _, name := range outputs {
		g.Output = append(g.Output, &ir.ValueInfoProto{Name: name})
	}
	return buildProvenanceModel(t, &ir.ModelProto{IrVersion: 8, OpsetImport: []*ir.OperatorSetIdProto{{Version: 15}}, Graph: g})
}

// Three times this dilation is 2 more than the largest number.
func TestConvDilationOverflow(t *testing.T) {
	g, m := graphModel(t, []int64{1, 1, 1, 64}, []*ir.TensorProto{floatInit("w", []int64{3, 1, 1, 4}, make([]float32, 12)...)}, []string{"y"},
		opNode("Conv", []string{"x", "w"}, []string{"y"}, intsAttr("dilations", 1, 6148914691236517206)))
	require.NoError(t, m.SetInput(0, dense([]int{1, 1, 1, 64}, make([]float32, 64))))
	require.Error(t, g.Run())
}

// Without anything to sum, products are 0.
func TestEmptyProducts(t *testing.T) {
	for rows := 1; rows < 9; rows++ {
		for _, constant := range []bool{false, true} {
			a, b := newDense(tensor.Shape{rows, 0}, tensor.Float32), newDense(tensor.Shape{0, 3}, tensor.Float32)
			out, err := (&matMulOp{dims: [2]int{2, 2}, constant: constant}).UsePreallocDo(dense([]int{rows, 3}, onesOf(rows*3)), a, b)
			require.NoError(t, err)
			require.Equal(t, make([]float32, rows*3), out.Data())
		}
	}
}

func onesOf(n int) []float32 {
	s := make([]float32, n)
	for i := range s {
		s[i] = 1
	}
	return s
}

func TestEmptyTensors(t *testing.T) {
	x := newDense(tensor.Shape{0, 2}, tensor.Int64)
	for name, op := range map[string]gorgonia.Op{
		"cast":            &castOp{to: tensor.Float32},
		"cast to same":    &castOp{to: tensor.Int64},
		"reverseSequence": &reverseSequenceOp{batchAxis: 1, seqLens: []int64{0, 0}},
		"gather":          &gatherOp{axis: 1, indices: []int64{1}, indicesShape: tensor.Shape{1}},
		"gather nothing":  &gatherOp{axis: 1, indices: []int64{}, indicesShape: tensor.Shape{0}},
		"not":             &notOp{},
	} {
		t.Run(name, func(t *testing.T) {
			out, err := op.Do(x)
			require.NoError(t, err)
			require.Equal(t, 0, out.Shape().TotalSize())
		})
	}
}

// The elements of a tensor can be in another order than its shape suggests.
func TestColumnMajorInputs(t *testing.T) {
	x := tensor.New(tensor.WithShape(2, 3), tensor.AsFortran([]float32{1, 2, 3, 4, 5, 6}))
	require.Equal(t, []float32{1, 4, 2, 5, 3, 6}, x.Data())
	d, err := denseValue(x)
	require.NoError(t, err)
	require.Equal(t, []float32{1, 2, 3, 4, 5, 6}, d.Data())

	b := tensor.New(tensor.WithShape(2, 2), tensor.AsFortran([]bool{true, false, true, true}))
	c := dense([]int{2, 2}, []bool{true, true, false, true})
	both, err := (&andOp{}).Do(b, c)
	require.NoError(t, err)
	require.Equal(t, []bool{true, false, false, true}, both.Data())
	not, err := (&notOp{}).Do(b)
	require.NoError(t, err)
	require.Equal(t, []bool{false, true, false, false}, not.Data())

	for op, want := range map[string][]float32{"Relu": {1, 2, 3, 4, 5, 6}, "Transpose": {1, 4, 2, 5, 3, 6}, "Neg": {-1, -2, -3, -4, -5, -6}, "Flatten": {1, 2, 3, 4, 5, 6}} {
		g, m := graphModel(t, []int64{2, 3}, nil, []string{"y"}, opNode(op, []string{"x"}, []string{"y"}))
		require.NoError(t, m.SetInput(0, x))
		require.NoError(t, g.Run())
		out, err := m.GetOutputTensors()
		require.NoError(t, err)
		got, err := denseValue(out[0].(*tensor.Dense))
		require.NoError(t, err)
		require.Equal(t, want, got.Data(), op)
	}
}

// A copy of strings has to keep them alive by itself.
func TestCopiedStrings(t *testing.T) {
	const n = 10000
	word := func(c string, i int) string { return strings.Repeat(c, 40+i%5) }
	words := func() *tensor.Dense {
		s := make([]string, n)
		for i := range s {
			s[i] = word("a", i)
		}
		return dense([]int{n}, s)
	}
	for name, copied := range map[string]func() gorgonia.Value{
		"output": func() gorgonia.Value {
			v, err := (&copyOp{}).Do(words())
			require.NoError(t, err)
			return v
		},
		"reshaped constant": func() gorgonia.Value {
			g := NewGraph()
			g.exprgraph = gorgonia.NewGraph()
			from, to := &Node{}, &Node{}
			from.setConstant(g, words(), "words")
			require.NoError(t, reshapeNodeTo(g, to, from, tensor.Shape{n / 10, 10}))
			return to.t
		},
	} {
		t.Run(name, func(t *testing.T) {
			kept := copied()
			var garbage []string
			for i := 0; i < 4; i++ {
				runtime.GC()
				for j := 0; j < n; j++ {
					garbage = append(garbage, word("c", j))
				}
			}
			for i, s := range kept.Data().([]string) {
				require.Equal(t, word("a", i), s)
			}
			runtime.KeepAlive(garbage)
		})
	}
}

// An output can be the next input, even if its memory is used again.
func TestOutputAsInput(t *testing.T) {
	for _, reuse := range []bool{false, true} {
		g, m := graphModel(t, []int64{6, 6}, []*ir.TensorProto{floatInit("w", []int64{6, 6}, identityTimes(6, 2)...), floatInit("one", []int64{1}, 1)}, []string{"y"},
			opNode("Add", []string{"x", "one"}, []string{"a"}), opNode("MatMul", []string{"a", "w"}, []string{"b"}), opNode("MatMul", []string{"x", "w"}, []string{"c"}),
			opNode("Add", []string{"b", "c"}, []string{"y"}))
		g.SetReuseResults(reuse)
		require.NoError(t, m.SetInput(0, dense([]int{6, 6}, make([]float32, 36))))
		want := float32(0)
		for i := 0; i < 6; i++ {
			require.NoError(t, g.Run())
			out, err := m.GetOutputTensors()
			require.NoError(t, err)
			want = (want+1)*2 + want*2
			for _, v := range out[0].Data().([]float32) {
				require.Equal(t, want, v, "run %d", i)
			}
			require.NoError(t, m.SetInput(0, out[0]))
		}
	}
}

func identityTimes(n int, v float32) []float32 {
	s := make([]float32, n*n)
	for i := 0; i < n; i++ {
		s[i*n+i] = v
	}
	return s
}

// A failed build must not leave a graph behind that the next run takes for complete.
func TestPanicWhileBuilding(t *testing.T) {
	register("TestPanic", func() operator { return panicking{} })
	defer delete(operators, opKey{onnx.NormalizeOpsetDomain(onnx.DefaultOpsetDomain), "TestPanic"})
	g, m := graphModel(t, []int64{2}, nil, []string{"y"}, opNode("Relu", []string{"x"}, []string{"a"}), opNode("TestPanic", []string{"a"}, []string{"y"}))
	require.NoError(t, m.SetInput(0, dense([]int{2}, []float32{1, 2})))
	for i := 0; i < 2; i++ {
		require.Panics(t, func() { _ = g.Run() }, "run %d", i)
	}
}

type panicking struct{}

func (panicking) init(onnx.Operation) error    { return nil }
func (panicking) apply(*Graph, ...*Node) error { panic("test") }

// A built graph is for inputs with as many dimensions as before.
func TestInputOfAnotherRank(t *testing.T) {
	g, m := graphModel(t, []int64{3}, []*ir.TensorProto{floatInit("w", []int64{3}, 1, 2, 3)}, []string{"y"}, opNode("Add", []string{"x", "w"}, []string{"y"}))
	require.Equal(t, []float32{1, 2, 3}, runFloats(t, g, m, []int{3}, 0, 0, 0)[0].Data())
	require.Error(t, m.SetInput(0, dense([]int{3, 1}, []float32{1, 1, 1})))
	require.Error(t, m.SetInput(0, dense([]int{1, 3}, []float32{1, 1, 1})))
	require.Equal(t, []float32{2, 3, 4}, runFloats(t, g, m, []int{3}, 1, 1, 1)[0].Data())
}
