package gorgonnx

import (
	"math/rand"
	"testing"

	"github.com/owulveryck/onnx-go/internal/onnx/ir"
	"github.com/stretchr/testify/require"
	"gorgonia.org/tensor"
)

// smallInts returns a tensor of numbers that a product of adds up without rounding.
func smallInts(r *rand.Rand, dt tensor.Dtype, shape ...int) *tensor.Dense {
	t := newDense(shape, dt)
	for i := 0; i < tensor.Shape(shape).TotalSize(); i++ {
		if v := r.Intn(19) - 9; dt == tensor.Float32 {
			t.Set(i, float32(v))
		} else {
			t.Set(i, float64(v))
		}
	}
	return t
}

func float(t *tensor.Dense, i int) float64 {
	if v, ok := t.Get(i).(float32); ok {
		return float64(v)
	}
	return t.Get(i).(float64)
}

func TestMatMulShapes(t *testing.T) {
	r := rand.New(rand.NewSource(1))
	ranks := map[[2]int]int{}
	for i := 0; i < 3000; i++ {
		dt := []tensor.Dtype{tensor.Float32, tensor.Float64}[r.Intn(2)]
		rows, k, cols := 1+r.Intn(9), 1+r.Intn(9), 1+r.Intn(20)
		// A batch, and what x and y have of it: maybe less dimensions, maybe some that are 1.
		batch := randomShape(r, r.Intn(4))
		part := func() []int {
			s := append([]int(nil), batch...)
			for d := range s {
				if r.Intn(3) == 0 {
					s[d] = 1
				}
			}
			return s[r.Intn(len(s)+1):]
		}
		batchX, batchY := part(), part()
		shapeX, shapeY := append(append([]int(nil), batchX...), rows, k), append(append([]int(nil), batchY...), k, cols)
		if r.Intn(5) == 0 {
			batchX, rows, shapeX = nil, 1, []int{k}
		}
		if r.Intn(5) == 0 {
			batchY, cols, shapeY = nil, 1, []int{k}
		}

		// The reference: every element from where its coordinates say
		rank := len(batchX)
		if len(batchY) > rank {
			rank = len(batchY)
		}
		full := make(tensor.Shape, rank)
		size := func(own []int, d int) int {
			if d += len(own) - rank; d >= 0 {
				return own[d]
			}
			return 1
		}
		for d := range full {
			full[d] = size(batchX, d)
			if n := size(batchY, d); n > full[d] {
				full[d] = n
			}
		}
		shape := full.Clone()
		if len(shapeX) > 1 {
			shape = append(shape, rows)
		}
		if len(shapeY) > 1 {
			shape = append(shape, cols)
		}
		x, y, want := smallInts(r, dt, shapeX...), smallInts(r, dt, shapeY...), newDense(shape, dt)
		at := make([]int, rank)
		for b := 0; b < full.TotalSize(); b++ {
			flatToCoordsInPlace(b, full, at)
			ix, iy := 0, 0
			for d, c := range at {
				nx, ny := size(batchX, d), size(batchY, d)
				ix, iy = ix*nx+c%nx, iy*ny+c%ny
			}
			for m := 0; m < rows; m++ {
				for n := 0; n < cols; n++ {
					var sum float64
					for j := 0; j < k; j++ {
						sum += float(x, (ix*rows+m)*k+j) * float(y, (iy*k+j)*cols+n)
					}
					if at := (b*rows+m)*cols + n; dt == tensor.Float32 {
						want.Set(at, float32(sum))
					} else {
						want.Set(at, sum)
					}
				}
			}
		}
		n := threads(1 + r.Intn(3))
		op := &matMulOp{dims: [2]int{len(shapeX), len(shapeY)}, constant: r.Intn(2) == 0, threads: &n}
		checkOp(t, op, want, x, y)
		ranks[op.dims]++
	}
	require.Len(t, ranks, 25) // 1 to 5 dimensions each
}

// The operator keeps what it prepares for a matrix, which must not end up in the
// product with another one.
func TestMatMulOfChangingMatrices(t *testing.T) {
	r := rand.New(rand.NewSource(1))
	op := &matMulOp{dims: [2]int{2, 2}}
	for i := 0; i < 50; i++ {
		rows, k, cols := 1+r.Intn(3), 1+r.Intn(3), 1+r.Intn(3)
		x, y := smallInts(r, tensor.Float32, rows, k), smallInts(r, tensor.Float32, k, cols)
		want, err := (&matMulOp{dims: [2]int{2, 2}}).Do(x, y)
		require.NoError(t, err)
		checkOp(t, op, want.(*tensor.Dense), x, y)
	}
}

func TestMatMulRefuses(t *testing.T) {
	for _, shapes := range [][2][]int{
		{{2, 3}, {2, 3}}, {{3}, {2}}, {{2, 1, 3}, {3, 3, 1}}, {{2, 3}, {2}},
	} {
		x, y := newDense(shapes[0], tensor.Float32), newDense(shapes[1], tensor.Float32)
		_, err := (&matMulOp{dims: [2]int{x.Dims(), y.Dims()}}).Do(x, y)
		require.Error(t, err, "%v", shapes)
	}
}

func TestGemmShapes(t *testing.T) {
	r := rand.New(rand.NewSource(1))
	for i := 0; i < 2000; i++ {
		dt := []tensor.Dtype{tensor.Float32, tensor.Float64}[r.Intn(2)]
		m, k, n := 1+r.Intn(9), 1+r.Intn(9), 1+r.Intn(20)
		threads := threads(1 + r.Intn(3))
		op := &gemm{
			alpha: float32(r.Intn(5) - 2), beta: float32(r.Intn(4) - 1), transA: r.Intn(2) == 0, transB: r.Intn(2) == 0,
			constant: r.Intn(2) == 0, threads: &threads,
		}
		shapeA, shapeB := []int{m, k}, []int{k, n}
		if op.transA {
			shapeA = []int{k, m}
		}
		if op.transB {
			shapeB = []int{n, k}
		}
		shapeC := [][]int{{m, n}, {m, 1}, {1, n}, {n}, {1}, {1, 1}}[r.Intn(6)]
		a, b, c := smallInts(r, dt, shapeA...), smallInts(r, dt, shapeB...), smallInts(r, dt, shapeC...)
		want := newDense([]int{m, n}, dt)
		for i := 0; i < m*n; i++ {
			row, col := i/n, i%n
			var sum float64
			for j := 0; j < k; j++ {
				atA, atB := row*k+j, j*n+col
				if op.transA {
					atA = j*m + row
				}
				if op.transB {
					atB = col*k + j
				}
				sum += float(a, atA) * float(b, atB)
			}
			atC := 0
			if cols := shapeC[len(shapeC)-1]; cols > 1 {
				atC = col
				if len(shapeC) == 2 && shapeC[0] > 1 {
					atC += row * cols
				}
			} else if len(shapeC) == 2 && shapeC[0] > 1 {
				atC = row
			}
			sum *= float64(op.alpha)
			if op.beta != 0 {
				sum += float64(op.beta) * float(c, atC)
			}
			if dt == tensor.Float32 {
				want.Set(i, float32(sum))
			} else {
				want.Set(i, sum)
			}
		}
		checkOp(t, op, want, a, b, c)
	}
}

// Operators prepare constant weights once, but a program can still replace them.
func TestReplacedWeights(t *testing.T) {
	x := []float32{1, 2, 3, 4}
	for _, tc := range []struct {
		op              string
		shape, wShape   []int64
		weight, another []float32
	}{
		{"MatMul", []int64{2, 2}, []int64{2, 2}, []float32{1, 0, 0, 1}, []float32{2, 0, 0, 2}},
		{"Gemm", []int64{2, 2}, []int64{2, 2}, []float32{1, 0, 0, 1}, []float32{2, 0, 0, 2}},
		{"Conv", []int64{1, 1, 2, 2}, []int64{1, 1, 1, 1}, []float32{1}, []float32{2}},
	} {
		t.Run(tc.op, func(t *testing.T) {
			in, wIn := make([]int, len(tc.shape)), make([]int, len(tc.shape))
			for i := range in {
				in[i], wIn[i] = int(tc.shape[i]), int(tc.wShape[i])
			}
			g, m := graphModel(t, tc.shape, []*ir.TensorProto{floatInit("w", tc.wShape, tc.weight...)}, []string{"y"},
				opNode(tc.op, []string{"x", "w"}, []string{"y"}))
			require.Equal(t, x, runFloats(t, g, m, in, x...)[0].Data())
			w, ok := m.GetNodeByName("w")
			require.True(t, ok)
			require.NoError(t, w.(*Node).SetTensor(tensor.New(tensor.WithShape(wIn...), tensor.WithBacking(tc.another))))
			for i := 0; i < 2; i++ {
				require.Equal(t, []float32{2, 4, 6, 8}, runFloats(t, g, m, in, x...)[0].Data())
				// One that is refused changes nothing
				wrong := append([]int(nil), wIn...)
				wrong[len(wrong)-1]++
				require.Error(t, w.(*Node).SetTensor(tensor.New(tensor.WithShape(wrong...), tensor.Of(tensor.Float32))))
			}
		})
	}
}
