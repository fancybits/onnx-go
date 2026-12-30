package gorgonnx

import (
	"errors"
	"fmt"
	"math/rand"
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
		"column": func() gorgonia.Value {
			pairs := make([]string, 2*n)
			for i := range pairs {
				pairs[i] = word("a", i/2)
				if i%2 == 1 {
					pairs[i] = pairs[i-1]
				}
			}
			view, err := dense([]int{n, 2}, pairs).Slice(nil, tensor.S(1))
			require.NoError(t, err)
			column, err := denseValue(view.(*tensor.Dense))
			require.NoError(t, err)
			return column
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

// Shapes that cannot be broadcast are an error, even with as many elements.
func TestMismatchedShapes(t *testing.T) {
	for _, op := range []string{"Min", "Max", "Add", "Sub", "Mul", "Div", "Less", "Greater"} {
		g, m := graphModel(t, []int64{2, 3}, []*ir.TensorProto{floatInit("w", []int64{3, 2}, 1, 2, 3, 4, 5, 6)}, []string{"y"}, opNode(op, []string{"x", "w"}, []string{"y"}))
		require.NoError(t, m.SetInput(0, dense([]int{2, 3}, make([]float32, 6))))
		require.Error(t, g.Run(), op)
	}
	a, b := dense([]int{2, 3}, make([]bool, 6)), dense([]int{3, 2}, make([]bool, 6))
	_, err := (&andOp{}).Do(a, b)
	require.Error(t, err)
	_, err = (&minMaxOp{}).Do(dense([]int{2, 3}, make([]int64, 6)), dense([]int{3, 2}, make([]int64, 6)))
	require.Error(t, err)
}

// Before opset 7, the attribute axis said which dimensions the second operand has.
func TestLegacyBroadcastAxis(t *testing.T) {
	bools := func(v ...bool) []bool { return v }
	for _, tc := range []struct {
		name  string
		opset int64
		op    string
		shape []int
		w     []int64
		attrs []*ir.AttributeProto
		want  interface{} // with x = 0, 1, 2, ... and w = 1, 2, 3, ...; nil for an error
	}{
		{"in the middle", 6, "Add", []int{1, 2, 2}, []int64{2}, []*ir.AttributeProto{intAttr("broadcast", 1), intAttr("axis", 1)}, []float32{1, 2, 4, 5}},
		{"sub", 6, "Sub", []int{1, 2, 2}, []int64{2}, []*ir.AttributeProto{intAttr("broadcast", 1), intAttr("axis", 1)}, []float32{-1, 0, 0, 1}},
		{"mul", 6, "Mul", []int{1, 2, 2}, []int64{2}, []*ir.AttributeProto{intAttr("broadcast", 1), intAttr("axis", 1)}, []float32{0, 1, 4, 6}},
		{"div", 6, "Div", []int{1, 2, 2}, []int64{2}, []*ir.AttributeProto{intAttr("broadcast", 1), intAttr("axis", 1)}, []float32{0, 1, 1, 1.5}},
		{"less", 6, "Less", []int{1, 2, 2}, []int64{2}, []*ir.AttributeProto{intAttr("broadcast", 1), intAttr("axis", 1)}, bools(true, false, false, false)},
		{"greater", 6, "Greater", []int{1, 2, 2}, []int64{2}, []*ir.AttributeProto{intAttr("broadcast", 1), intAttr("axis", 1)}, bools(false, false, false, true)},
		{"only there", 6, "Add", []int{1, 2, 3}, []int64{2}, []*ir.AttributeProto{intAttr("broadcast", 1), intAttr("axis", 1)}, []float32{1, 2, 3, 5, 6, 7}},
		{"first", 6, "Add", []int{2, 2}, []int64{2}, []*ir.AttributeProto{intAttr("broadcast", 1), intAttr("axis", 0)}, []float32{1, 2, 4, 5}},
		{"last", 6, "Add", []int{2, 2}, []int64{2}, []*ir.AttributeProto{intAttr("broadcast", 1), intAttr("axis", 1)}, []float32{1, 3, 3, 5}},
		{"without axis", 6, "Add", []int{2, 2}, []int64{2}, []*ir.AttributeProto{intAttr("broadcast", 1)}, []float32{1, 3, 3, 5}},
		{"default axis", 6, "Add", []int{2, 2}, []int64{2}, []*ir.AttributeProto{intAttr("broadcast", 1), intAttr("axis", -1)}, []float32{1, 3, 3, 5}},
		{"past the end", 6, "Add", []int{2, 2}, []int64{2}, []*ir.AttributeProto{intAttr("broadcast", 1), intAttr("axis", 2)}, nil},
		{"does not fit there", 6, "Add", []int{2, 3}, []int64{3}, []*ir.AttributeProto{intAttr("broadcast", 1), intAttr("axis", 0)}, nil},
		{"newer opset", 7, "Add", []int{2, 2}, []int64{2}, []*ir.AttributeProto{intAttr("broadcast", 1), intAttr("axis", 0)}, []float32{1, 3, 3, 5}},
	} {
		t.Run(tc.name, func(t *testing.T) {
			w := make([]float32, tc.w[0])
			for i := range w {
				w[i] = float32(i + 1)
			}
			dims := make([]int64, len(tc.shape))
			for i, d := range tc.shape {
				dims[i] = int64(d)
			}
			g, m := singleOpModel(t, tc.opset, tc.op, dims, []*ir.TensorProto{floatInit("w", tc.w, w...)}, tc.attrs...)
			if tc.want == nil {
				require.NoError(t, m.SetInput(0, dense(tc.shape, make([]float32, tensor.Shape(tc.shape).TotalSize()))))
				require.Error(t, g.Run())
				return
			}
			require.Equal(t, tc.want, runRange(t, g, m, tc.shape...).Data())
		})
	}
}

// Callers may refill the memory of an input instead of setting it again, also if an
// output is in that memory.
func TestRefilledInput(t *testing.T) {
	g, m := graphModel(t, []int64{2, 2, 2}, []*ir.TensorProto{floatInit("one", []int64{1}, 1)}, []string{"y", "z"},
		opNode("Flatten", []string{"x"}, []string{"y"}), opNode("Add", []string{"x", "one"}, []string{"z"}))
	g.SetReuseResults(true)
	in := make([]float32, 8)
	require.NoError(t, m.SetInput(0, dense([]int{2, 2, 2}, in)))
	for run := 1; run < 6; run++ {
		for i := range in {
			in[i] = float32(run)
		}
		require.NoError(t, g.Run())
		out, err := m.GetOutputTensors()
		require.NoError(t, err)
		require.Equal(t, in, out[0].Data(), "run %d", run)
		require.Equal(t, float32(run+1), out[1].Data().([]float32)[0], "run %d", run)
	}
	// The other output is in memory that is used again.
	for run := 0; run < 4; run++ {
		out, err := m.GetOutputTensors()
		require.NoError(t, err)
		next := out[1].(*tensor.Dense).ShallowClone()
		require.NoError(t, next.Reshape(2, 2, 2))
		require.NoError(t, m.SetInput(0, next))
		require.NoError(t, g.Run())
		out, err = m.GetOutputTensors()
		require.NoError(t, err)
		require.Equal(t, float32(run+6), out[0].Data().([]float32)[7])
		require.Equal(t, float32(run+7), out[1].Data().([]float32)[7])
	}
}

func TestReuseWithEmptyTensors(t *testing.T) {
	g, m := graphModel(t, []int64{2, 4}, []*ir.TensorProto{intInit("from", 1), intInit("to", 1)}, []string{"y", "z"},
		opNode("Slice", []string{"x", "from", "to"}, []string{"y"}), opNode("Relu", []string{"x"}, []string{"z"}))
	g.SetReuseResults(true)
	for i := 0; i < 3; i++ {
		require.Equal(t, 0, runFloats(t, g, m, []int{2, 4}, make([]float32, 8)...)[0].Shape().TotalSize())
	}
	g, m = graphModel(t, []int64{0, 4}, nil, []string{"y"}, opNode("Cast", []string{"x"}, []string{"y"}, intAttr("to", int64(ir.TensorProto_INT64))))
	g.SetReuseResults(true)
	require.NoError(t, m.SetInput(0, newDense(tensor.Shape{0, 4}, tensor.Float32)))
	for i := 0; i < 3; i++ {
		require.NoError(t, g.Run())
	}
}

// Slices and transposes of all sorts, and those of them, have the elements that At
// finds.
func TestDenseValueOfViews(t *testing.T) {
	r := rand.New(rand.NewSource(1))
	for i := 0; i < 10000; i++ {
		shape := make([]int, 1+r.Intn(4))
		for d := range shape {
			shape[d] = 1 + r.Intn(4)
		}
		data := make([]float32, tensor.Shape(shape).TotalSize())
		for j := range data {
			data[j] = float32(j)
		}
		x := dense(shape, data)
		what := fmt.Sprint(shape)
		for step := 0; step < 3 && x.Dims() > 0; step++ {
			if r.Intn(2) == 0 {
				perm := r.Perm(x.Dims())
				what += fmt.Sprint(" transpose ", perm)
				if err := x.T(perm...); err != nil {
					_, ok := err.(tensor.NoOpError)
					require.True(t, ok, "%s: %v", what, err)
				}
			}
			slices := make([]tensor.Slice, x.Dims())
			for d, n := range x.Shape() {
				if r.Intn(2) == 0 {
					from := r.Intn(n)
					to := from + 1 + r.Intn(n-from)
					slices[d] = tensor.S(from, to)
					what += fmt.Sprintf(" slice %d %d:%d", d, from, to)
				}
			}
			view, err := x.Slice(slices...)
			require.NoError(t, err, what)
			x = view.(*tensor.Dense)
		}
		got, err := denseValue(x)
		require.NoError(t, err, what)
		require.True(t, sameDims(x.Shape(), got.Shape()), what)
		all, err := elements(got)
		require.NoError(t, err, what)
		require.Len(t, all, x.Shape().TotalSize(), what)
		for j, v := range all.([]float32) {
			want := x.Data()
			if x.Dims() > 0 {
				at, rest := make([]int, x.Dims()), j
				for d := len(at) - 1; d >= 0; d-- {
					at[d], rest = rest%x.Shape()[d], rest/x.Shape()[d]
				}
				want, err = x.At(at...)
				require.NoError(t, err, what)
			}
			require.Equal(t, want, v, "%s: element %d of shape %v, strides %v", what, j, x.Shape(), x.Strides())
		}
	}
}

// The library gives column-major tensors without a second dimension to order fewer
// strides than dimensions.
func TestColumnMajorVectors(t *testing.T) {
	for _, shape := range [][]int{{3}, {1, 3}, {3, 1}, {1, 3, 1}, {1, 1}, {1, 1, 1, 1}, {1}, {1, 2, 2}, {2, 1, 2}} {
		data := []float32{1, 2, 3, 4}[:tensor.Shape(shape).TotalSize()]
		x := tensor.New(tensor.WithShape(shape...), tensor.AsFortran(append([]float32(nil), data...)))
		for name, f := range map[string]func() (*tensor.Dense, error){
			"denseValue": func() (*tensor.Dense, error) { return denseValue(x) },
			"rowMajor":   func() (*tensor.Dense, error) { return rowMajor(x) },
		} {
			got, err := f()
			require.NoError(t, err, "%s %v", name, shape)
			require.True(t, sameDims(shape, got.Shape()), "%s %v", name, shape)
			all, err := elements(got)
			require.NoError(t, err)
			require.Equal(t, data, all, "%s %v", name, shape)
		}
	}
}

// After a run that failed, an input can still be refilled.
func TestRefilledInputAfterFailure(t *testing.T) {
	for i := 0; i < 8; i++ {
		failFirst, panics, last := i&1 != 0, i&2 != 0, i&4 != 0
		register("TestFail", func() operator { return &failing{panics: panics} })
		defer delete(operators, opKey{onnx.NormalizeOpsetDomain(onnx.DefaultOpsetDomain), "TestFail"})
		nodes := []*ir.NodeProto{opNode("TestFail", []string{"x"}, []string{"z"}), opNode("Flatten", []string{"x"}, []string{"y"})}
		outputs := []string{"z", "y"}
		if last { // the view is there when the run fails
			nodes[0], nodes[1] = nodes[1], nodes[0]
			outputs[0], outputs[1] = "y", "z"
		}
		g, m := graphModel(t, []int64{2, 2}, nil, outputs, nodes...)
		g.SetReuseResults(true)
		a, b := []float32{1, 1, 1, 1}, []float32{-1, 1, 1, 1}
		if !failFirst {
			require.NoError(t, m.SetInput(0, dense([]int{2, 2}, a)))
			require.NoError(t, g.Run())
		}
		require.NoError(t, m.SetInput(0, dense([]int{2, 2}, b)))
		if panics {
			require.Panics(t, func() { _ = g.Run() })
		} else {
			require.Error(t, g.Run())
		}
		if failFirst {
			a, b[0] = b, 1
		} else {
			require.NoError(t, m.SetInput(0, dense([]int{2, 2}, a)))
		}
		for run := 0; run < 4; run++ {
			a[3] = float32(run)
			require.NoError(t, g.Run())
			out, err := m.GetOutputTensors()
			require.NoError(t, err)
			require.Equal(t, a, out[0].Data(), "case %d, run %d", i, run)
			require.Equal(t, a, out[1].Data(), "case %d, run %d", i, run)
		}
	}
}

// failing copies its input, unless that starts with a negative number.
type failing struct {
	copyOp
	panics bool
}

func (*failing) init(onnx.Operation) error { return nil }

func (f *failing) apply(g *Graph, ns ...*Node) (err error) {
	ns[0].gorgoniaNode, err = gorgonia.ApplyOp(f, getOrderedChildren(g.g, ns[0])[0].gorgoniaNode)
	return err
}

func (f *failing) Do(inputs ...gorgonia.Value) (gorgonia.Value, error) {
	if inputs[0].Data().([]float32)[0] < 0 {
		if f.panics {
			panic("negative")
		}
		return nil, errors.New("negative")
	}
	return f.copyOp.Do(inputs...)
}

func (*failing) String() string { return "Fail" }

// Whether results are reused can change between runs.
func TestChangeReuseResults(t *testing.T) {
	for _, reuse := range []bool{false, true} {
		g, m := graphModel(t, []int64{2, 2}, []*ir.TensorProto{floatInit("one", []int64{1}, 1)}, []string{"y", "z"},
			opNode("Flatten", []string{"x"}, []string{"y"}), opNode("Add", []string{"x", "one"}, []string{"z"}))
		in := []float32{0, 0, 0, 0}
		run := func(want float32) *tensor.Dense {
			require.NoError(t, g.Run())
			out, err := m.GetOutputTensors()
			require.NoError(t, err)
			require.Equal(t, []float32{want, want, want, want}, out[0].Data())
			require.Equal(t, []float32{want + 1, want + 1, want + 1, want + 1}, out[1].Data())
			return out[1].(*tensor.Dense)
		}
		fill := func(v float32) {
			for i := range in {
				in[i] = v
			}
		}
		g.SetReuseResults(reuse)
		require.NoError(t, m.SetInput(0, dense([]int{2, 2}, in)))
		run(0)
		g.SetReuseResults(!reuse)
		for i := 1; i < 4; i++ {
			fill(float32(i))
			run(float32(i))
		}
		z := run(3)
		g.SetReuseResults(reuse)
		for i := 4; i < 8; i++ {
			require.NoError(t, m.SetInput(0, z))
			z = run(float32(i))
			g.SetReuseResults(i%2 == 0)
		}
	}
}
