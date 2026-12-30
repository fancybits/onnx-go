package gorgonnx

import (
	"errors"
	"fmt"
	"hash"

	"github.com/chewxy/hm"
	"github.com/owulveryck/onnx-go"
	"github.com/owulveryck/onnx-go/internal/kernel"
	"gorgonia.org/gorgonia"
	"gorgonia.org/tensor"
)

// https://github.com/onnx/onnx/blob/main/docs/Operators.md#MatMul
//
// It follows numpy.matmul: the last two dimensions are matrices and the ones
// before them broadcast. A vector on the left is a row and one on the right is
// a column, and the dimension that adds is not part of the result.

func init() {
	register("MatMul", newMatMul)
}

func newMatMul() operator {
	return &matMul{}
}

type matMul struct{}

func (a *matMul) init(o onnx.Operation) error {
	return nil
}

func (a *matMul) apply(g *Graph, ns ...*Node) error {
	n := ns[0]
	children := getOrderedChildren(g.g, n)
	err := checkCondition(children, 2)
	if err != nil {
		return err
	}
	x, y := children[0].gorgoniaNode, children[1].gorgoniaNode
	if x.Dims() == 0 || y.Dims() == 0 {
		return errors.New("matmul: a scalar is not allowed")
	}
	if dt := x.Dtype(); dt != tensor.Float32 && dt != tensor.Float64 {
		return &onnx.ErrNotImplemented{
			Operator: "MatMul",
			Message:  fmt.Sprintf("type %v is not supported", dt),
		}
	}
	op := &matMulOp{dims: [2]int{x.Dims(), y.Dims()}, constant: isConstNode(children[1]), threads: g.threads}
	n.gorgoniaNode, err = gorgonia.ApplyOp(op, x, y)
	return err
}

// matMulOp multiplies the matrices of x with those of y.
type matMulOp struct {
	pureOp
	newResult
	dims     [2]int // of x and y
	constant bool   // y is the same in every run
	threads  *threads

	product32 product[float32]
	product64 product[float64]
}

// product is a kernel.MatMul for the matrix (k, n) that it was last used with.
type product[T kernel.Float] struct {
	*kernel.MatMul[T]
	k, n int
}

func (m *matMulOp) Arity() int { return 2 }

func (m *matMulOp) Type() hm.Type {
	a := hm.TypeVariable('a')
	of := func(dims int) hm.Type {
		if dims == 0 {
			return a
		}
		return gorgonia.TensorType{Dims: dims, Of: a}
	}
	dims := 2
	for _, d := range m.dims {
		if d > dims {
			dims = d
		}
	}
	for _, d := range m.dims {
		if d == 1 {
			dims--
		}
	}
	return hm.NewFnType(of(m.dims[0]), of(m.dims[1]), of(dims))
}

// matMulShapes are the shapes of a product: rows by k times k by cols, for each of
// a batch. Those of the batch of x and y have as many dimensions as it has itself.
type matMulShapes struct {
	rows, k, cols         int
	batch, batchX, batchY tensor.Shape
	result                tensor.Shape
}

func newMatMulShapes(x, y tensor.Shape) (s matMulShapes, err error) {
	if len(x) == 0 || len(y) == 0 {
		return s, errors.New("matmul: a scalar is not allowed")
	}
	// What a vector lacks is left out of the result.
	var rows, cols tensor.Shape
	if len(x) == 1 {
		x = tensor.Shape{1, x[0]}
	} else {
		rows = tensor.Shape{x[len(x)-2]}
	}
	if len(y) == 1 {
		y = tensor.Shape{y[0], 1}
	} else {
		cols = tensor.Shape{y[len(y)-1]}
	}
	split := func(s tensor.Shape) (batch tensor.Shape, m, n int) { return s[:len(s)-2], s[len(s)-2], s[len(s)-1] }
	batchX, m, k := split(x)
	batchY, k2, n := split(y)
	if k != k2 {
		return s, fmt.Errorf("matmul: shapes %v and %v do not fit", x, y)
	}
	s.rows, s.k, s.cols = m, k, n
	if s.batch, s.batchX, s.batchY, err = broadcastShapes(batchX, batchY); err != nil {
		return s, fmt.Errorf("matmul: %w", err)
	}
	s.result = append(append(s.batch.Clone(), rows...), cols...)
	return s, nil
}

func (m *matMulOp) InferShape(inputs ...gorgonia.DimSizer) (tensor.Shape, error) {
	x, okX := inputs[0].(tensor.Shape)
	y, okY := inputs[1].(tensor.Shape)
	if !okX || !okY || len(x) != m.dims[0] || len(y) != m.dims[1] {
		return nil, fmt.Errorf("matmul: unexpected input shapes %v and %v", inputs[0], inputs[1])
	}
	s, err := newMatMulShapes(x, y)
	return s.result, err
}

func (m *matMulOp) Do(inputs ...gorgonia.Value) (gorgonia.Value, error) {
	return m.UsePreallocDo(nil, inputs...)
}

// UsePreallocDo lets the VM choose the memory of the result.
func (m *matMulOp) UsePreallocDo(prealloc gorgonia.Value, inputs ...gorgonia.Value) (gorgonia.Value, error) {
	x, err := denseValue(inputs[0])
	if err != nil {
		return nil, fmt.Errorf("%v: %w", m, err)
	}
	y, err := denseValue(inputs[1])
	if err != nil {
		return nil, fmt.Errorf("%v: %w", m, err)
	}
	s, err := newMatMulShapes(x.Shape(), y.Shape())
	if err != nil {
		return nil, err
	}
	out := reuse(prealloc, s.result, x.Dtype())
	switch x.Dtype() {
	case tensor.Float32:
		m.product32.run(m, s, out.Float32s(), x.Float32s(), y.Float32s())
	case tensor.Float64:
		m.product64.run(m, s, out.Float64s(), x.Float64s(), y.Float64s())
	default:
		return nil, fmt.Errorf("%v: unsupported type %v", m, x.Dtype())
	}
	return out, nil
}

func (p *product[T]) run(m *matMulOp, s matMulShapes, out, x, y []T) {
	if len(out) == 0 {
		return
	}
	threads := m.threads.count()
	if s.batchY.TotalSize() == 1 {
		// All matrices of x are the rows of one.
		p.mul(threads, m.constant, out, x, y, s.k, s.cols)
		return
	}
	sizeX, sizeY, size := s.rows*s.k, s.k*s.cols, s.rows*s.cols
	at, last := make([]int, len(s.batch)), -1
	for i := 0; i < s.batch.TotalSize(); i++ {
		flatToCoordsInPlace(i, s.batch, at)
		ix, iy := 0, 0
		for d, c := range at {
			ix, iy = ix*s.batchX[d], iy*s.batchY[d]
			if s.batchX[d] > 1 {
				ix += c
			}
			if s.batchY[d] > 1 {
				iy += c
			}
		}
		z, x, y := out[i*size:(i+1)*size], x[ix*sizeX:(ix+1)*sizeX], y[iy*sizeY:(iy+1)*sizeY]
		if s.rows <= fewRows {
			kernel.MulRows(threads, z, x, y, s.k, s.cols)
			continue
		}
		if iy != last {
			p.set(y, s.k, s.cols)
			last = iy
		}
		p.Run(threads, z, x)
	}
}

// fewRows is up to how many rows it takes longer to prepare a matrix than to
// multiply them with it as it is.
const fewRows = 4

// mul sets out to the product of x, which has k columns, and y, which is (k, n). If
// y is constant, it has to be the same every time.
func (p *product[T]) mul(threads int, constant bool, out, x, y []T, k, n int) {
	rows := len(out) / n
	if rows == 1 || (!constant && rows <= fewRows) {
		kernel.MulRows(threads, out, x, y, k, n)
		return
	}
	if !constant || p.MatMul == nil {
		p.set(y, k, n)
	}
	p.Run(threads, out, x)
}

// set makes y, which is (k, n), the right operand.
func (p *product[T]) set(y []T, k, n int) {
	if p.MatMul == nil || p.k != k || p.n != n {
		*p = product[T]{kernel.NewMatMul(y, k, n), k, n}
		return
	}
	p.Set(y)
}

func (m *matMulOp) String() string {
	return fmt.Sprintf("MatMul(dims: %v, constant: %v)", m.dims, m.constant)
}
func (m *matMulOp) WriteHash(h hash.Hash) { writeString(h, m) }
func (m *matMulOp) Hashcode() uint32      { return hashString(m) }
