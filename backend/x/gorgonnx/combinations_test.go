package gorgonnx

import (
	"archive/tar"
	"compress/gzip"
	"errors"
	"fmt"
	"io"
	"math"
	"os"
	"strconv"
	"strings"
	"testing"

	"github.com/owulveryck/onnx-go"
	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
	"gorgonia.org/tensor"
)

// TestCombinations runs small random graphs and compares the results with those of
// onnxruntime. testdata/combinations.py makes the file with the graphs, and describes
// it. To run others, for example more or larger ones, set COMBINATIONS to another file.
func TestCombinations(t *testing.T) {
	path := os.Getenv("COMBINATIONS")
	if path == "" {
		path = "testdata/combinations.tar.gz"
	}
	f, err := os.Open(path)
	require.NoError(t, err)
	defer f.Close()
	z, err := gzip.NewReader(f)
	require.NoError(t, err)

	// The files of a graph follow each other.
	graphs, name, files := 0, "", combination{}
	run := func() {
		if name == "" {
			return
		}
		graphs++
		files := files
		t.Run(name, func(t *testing.T) {
			t.Parallel()
			files.test(t)
		})
	}
	for r := tar.NewReader(z); ; {
		h, err := r.Next()
		if errors.Is(err, io.EOF) {
			break
		}
		require.NoError(t, err)
		data, err := io.ReadAll(r)
		require.NoError(t, err)
		graph, file, _ := strings.Cut(h.Name, "/")
		if graph != name {
			run()
			name, files = graph, combination{}
		}
		files[file] = data
	}
	run()
	assert.NotZero(t, graphs)
}

// combination is a graph of TestCombinations: the files by name.
type combination map[string][]byte

func (c combination) test(t *testing.T) {
	defer func() {
		if r := recover(); r != nil {
			t.Error(r)
		}
		if t.Failed() {
			t.Logf("%s", c["graph.txt"])
		}
	}()
	for _, reuse := range []bool{false, true} {
		g := NewGraph()
		g.SetReuseResults(reuse)
		if reuse {
			g.SetThreads(4)
		}
		m := onnx.NewModel(g)
		require.NoError(t, m.UnmarshalBinary(c["model.onnx"]))

		// Another run must not change the results of the one before, or its inputs.
		var before []tensor.Tensor
		last := 0
		for _, set := range []int{0, 1, 2, 0} {
			if _, ok := c[fmt.Sprintf("%d/out_0.pb", set)]; !ok {
				continue
			}
			inputs := c.tensors(t, set, "in")
			for i, x := range inputs {
				require.NoError(t, m.SetInput(i, x))
			}
			require.NoError(t, g.Run())
			outputs, err := m.GetOutputTensors()
			require.NoError(t, err)
			what := fmt.Sprintf("reuse %v, set %d after %d", reuse, set, last)
			c.compare(t, what, outputs, set)
			if !reuse {
				c.compare(t, what+", earlier", before, last)
			}
			for i, x := range c.tensors(t, set, "in") {
				assert.Empty(t, difference(inputs[i], x, 0), "%s, input %d", what, i)
			}
			if t.Failed() {
				return
			}
			before, last = outputs, set
		}
	}
}

// tensors returns the inputs or the outputs of a set.
func (c combination) tensors(t *testing.T, set int, kind string) (ts []tensor.Tensor) {
	for {
		data, ok := c[fmt.Sprintf("%d/%s_%d.pb", set, kind, len(ts))]
		if !ok {
			return ts
		}
		x, err := onnx.NewTensor(data)
		require.NoError(t, err)
		ts = append(ts, x)
	}
}

func (c combination) compare(t *testing.T, what string, outputs []tensor.Tensor, set int) {
	if outputs == nil {
		return
	}
	want := c.tensors(t, set, "out")
	require.Len(t, outputs, len(want))
	for i, out := range outputs {
		tolerance := 0.0
		if s, ok := c[fmt.Sprintf("%d/tol_%d.txt", set, i)]; ok {
			var err error
			tolerance, err = strconv.ParseFloat(string(s), 64)
			require.NoError(t, err)
		}
		assert.Empty(t, difference(out, want[i], tolerance), "%s, output %d", what, i)
	}
}

// difference describes how two tensors differ, if they do by more than the tolerance.
func difference(got, want tensor.Tensor, tolerance float64) string {
	if got.Dtype() != want.Dtype() || !sameDims(got.Shape(), want.Shape()) {
		return fmt.Sprintf("%v%v instead of %v%v", got.Dtype(), got.Shape(), want.Dtype(), want.Shape())
	}
	worst, where := 0.0, ""
	g, w := values(got), values(want)
	for i := range w {
		d := math.Abs(g[i] - w[i])
		near := tolerance > 0 && !math.IsInf(w[i], 0) && d <= tolerance+3e-6*math.Abs(w[i])
		if g[i] == w[i] || math.IsNaN(g[i]) && math.IsNaN(w[i]) || near {
			continue
		}
		if where == "" || !(d <= worst) {
			worst, where = d, fmt.Sprintf("element %d is %v instead of %v, tolerance %v", i, g[i], w[i], tolerance)
		}
	}
	return where
}

// values returns the elements of t in the order of its shape.
func values(t tensor.Tensor) []float64 {
	x, err := rowMajor(t.(*tensor.Dense))
	if err != nil {
		panic(err)
	}
	data, err := elements(x)
	if err != nil {
		panic(err)
	}
	var v []float64
	switch data := data.(type) {
	case []float32:
		v = floats(data)
	case []float64:
		v = data
	case []int64:
		v = floats(data)
	case []int32:
		v = floats(data)
	case []bool:
		v = make([]float64, len(data))
		for i, b := range data {
			if b {
				v[i] = 1
			}
		}
	default:
		panic(fmt.Sprintf("unexpected type %v", t.Dtype()))
	}
	return v
}

func floats[T float32 | int32 | int64](x []T) []float64 {
	v := make([]float64, len(x))
	for i := range x {
		v[i] = float64(x[i])
	}
	return v
}
