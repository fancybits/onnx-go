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
	xShape, yShape := x.Shape(), y.Shape()
	if len(xShape) == 0 || len(yShape) == 0 {
		return errors.New("matmul: a scalar is not allowed")
	}
	if dt := x.Dtype(); len(xShape) >= 2 && len(yShape) == 2 && isConstNode(children[1]) && (dt == tensor.Float32 || dt == tensor.Float64) {
		n.gorgoniaNode, err = gorgonia.ApplyOp(&constMatMulOp{dims: len(xShape), threads: g.threads}, x, y)
		return err
	}
	if len(xShape) <= 2 && len(yShape) <= 2 {
		n.gorgoniaNode, err = gorgonia.Mul(x, y)
		return err
	}

	// What a vector lacks is left out of the result.
	var rows, cols tensor.Shape
	if len(xShape) == 1 {
		xShape = tensor.Shape{1, xShape[0]}
	} else {
		rows = tensor.Shape{xShape[len(xShape)-2]}
	}
	if len(yShape) == 1 {
		yShape = tensor.Shape{yShape[0], 1}
	} else {
		cols = tensor.Shape{yShape[len(yShape)-1]}
	}
	xBatch, xMatrix := xShape[:len(xShape)-2], xShape[len(xShape)-2:]
	yBatch, yMatrix := yShape[:len(yShape)-2], yShape[len(yShape)-2:]
	if xMatrix[1] != yMatrix[0] {
		return fmt.Errorf("matmul: shapes %v and %v do not fit", children[0].gorgoniaNode.Shape(), children[1].gorgoniaNode.Shape())
	}

	batch, err := broadcastBatch(xBatch, yBatch)
	if err != nil {
		return err
	}
	if x, err = flattenBatch(x, xBatch, batch, xMatrix); err != nil {
		return err
	}
	if y, err = flattenBatch(y, yBatch, batch, yMatrix); err != nil {
		return err
	}
	if xn, yn := x.Shape()[0], y.Shape()[0]; xn != yn {
		// One of them is 1.
		pattern := gorgonia.NewBroadcastPattern([]byte{0}, nil)
		if yn == 1 {
			pattern = gorgonia.NewBroadcastPattern(nil, []byte{0})
		}
		if x, y, err = gorgonia.Broadcast(x, y, pattern); err != nil {
			return err
		}
	}
	product, err := gorgonia.BatchedMatMul(x, y)
	if err != nil {
		return err
	}
	shape := append(append(batch.Clone(), rows...), cols...)
	if sameDims(shape, product.Shape()) {
		n.gorgoniaNode = product
		return nil
	}
	n.gorgoniaNode, err = gorgonia.Reshape(product, shape)
	return err
}

// broadcastBatch returns the batch dimensions of the result.
func broadcastBatch(a, b tensor.Shape) (tensor.Shape, error) {
	rank := len(a)
	if len(b) > rank {
		rank = len(b)
	}
	a, b = padShapeFront(a, rank), padShapeFront(b, rank)
	out := make(tensor.Shape, rank)
	for i := range out {
		switch {
		case a[i] == b[i] || b[i] == 1:
			out[i] = a[i]
		case a[i] == 1:
			out[i] = b[i]
		default:
			return nil, fmt.Errorf("matmul: batch dimensions %v and %v do not broadcast", a, b)
		}
	}
	return out, nil
}

// flattenBatch broadcasts the batch dimensions of x from own to batch and folds
// them into one, giving (B, M, N), or (1, M, N) if all of x is to be repeated.
func flattenBatch(x *gorgonia.Node, own, batch, matrix tensor.Shape) (*gorgonia.Node, error) {
	own = padShapeFront(own, len(batch))
	total, ownTotal := 1, 1
	for i := range batch {
		total *= batch[i]
		ownTotal *= own[i]
	}

	var err error
	if ownTotal != total && ownTotal != 1 {
		// Only some of the dimensions broadcast, so it takes a tile of them.
		if x, err = gorgonia.Reshape(x, append(own.Clone(), matrix...)); err != nil {
			return nil, err
		}
		repeats := make([]int64, len(batch))
		for i := range repeats {
			repeats[i] = int64(batch[i] / own[i])
		}
		if x, err = gorgonia.ApplyOp(&tileOp{repeats: repeats}, x); err != nil {
			return nil, err
		}
		ownTotal = total
	}
	if flat := append(tensor.Shape{ownTotal}, matrix...); !sameDims(flat, x.Shape()) {
		if x, err = gorgonia.Reshape(x, flat); err != nil {
			return nil, err
		}
	}
	return x, nil
}

// constMatMulOp multiplies x (..., M, K) with a matrix y (K, N) that is the same
// in every run.
type constMatMulOp struct {
	pureOp
	newResult
	dims    int // of x
	threads *threads

	product32 *kernel.MatMul[float32]
	product64 *kernel.MatMul[float64]
}

func (m *constMatMulOp) Arity() int { return 2 }

func (m *constMatMulOp) Type() hm.Type {
	a := hm.TypeVariable('a')
	x := gorgonia.TensorType{Dims: m.dims, Of: a}
	return hm.NewFnType(x, gorgonia.TensorType{Dims: 2, Of: a}, x)
}

func (m *constMatMulOp) InferShape(inputs ...gorgonia.DimSizer) (tensor.Shape, error) {
	x, okX := inputs[0].(tensor.Shape)
	y, okY := inputs[1].(tensor.Shape)
	if !okX || !okY || len(x) != m.dims || len(y) != 2 || x[len(x)-1] != y[0] {
		return nil, fmt.Errorf("matmul: shapes %v and %v do not fit", inputs[0], inputs[1])
	}
	return append(x[:len(x)-1].Clone(), y[1]), nil
}

func (m *constMatMulOp) Do(inputs ...gorgonia.Value) (gorgonia.Value, error) {
	return m.UsePreallocDo(nil, inputs...)
}

// UsePreallocDo lets the VM choose the memory of the result.
func (m *constMatMulOp) UsePreallocDo(prealloc gorgonia.Value, inputs ...gorgonia.Value) (gorgonia.Value, error) {
	x, err := denseValue(inputs[0])
	if err != nil {
		return nil, fmt.Errorf("%v: %w", m, err)
	}
	y, err := denseValue(inputs[1])
	if err != nil {
		return nil, fmt.Errorf("%v: %w", m, err)
	}
	shape, err := m.InferShape(x.Shape(), y.Shape())
	if err != nil {
		return nil, err
	}
	out := reuse(prealloc, shape, x.Dtype())
	k, n := y.Shape()[0], y.Shape()[1]
	switch x.Dtype() {
	case tensor.Float32:
		if m.product32 == nil {
			m.product32 = kernel.NewMatMul(y.Float32s(), k, n)
		}
		m.product32.Run(m.threads.count(), out.Float32s(), x.Float32s())
	case tensor.Float64:
		if m.product64 == nil {
			m.product64 = kernel.NewMatMul(y.Float64s(), k, n)
		}
		m.product64.Run(m.threads.count(), out.Float64s(), x.Float64s())
	default:
		return nil, fmt.Errorf("%v: unsupported type %v", m, x.Dtype())
	}
	return out, nil
}

func (m *constMatMulOp) String() string        { return fmt.Sprintf("ConstMatMul(%d)", m.dims) }
func (m *constMatMulOp) WriteHash(h hash.Hash) { writeString(h, m) }
func (m *constMatMulOp) Hashcode() uint32      { return hashString(m) }
