package gorgonnx

import (
	"errors"
	"fmt"
	"hash"

	"github.com/chewxy/hm"
	"github.com/owulveryck/onnx-go"
	"gorgonia.org/gorgonia"
	"gorgonia.org/tensor"
)

func init() {
	register("Gemm", newGemm)
}

func newGemm() operator {
	return &gemm{
		alpha:  1.0,
		beta:   1.0,
		transA: false,
		transB: false,
	}
}

type gemm struct {
	pureOp
	newResult
	alpha  float32 // Scalar multiplier for the product of input tensors A * B. default is 1.0
	beta   float32 // Scalar multiplier for input tensor C. default is 1.0
	transA bool    // Whether A should be transposed
	transB bool    // Whether B should be transposed

	constant  bool // B is the same in every run
	threads   *threads
	product32 product[float32]
	product64 product[float64]
}

func (o *gemm) Arity() int {
	return 3
}

func (o *gemm) Type() hm.Type {
	t := gorgonia.TensorType{Dims: 2, Of: hm.TypeVariable('a')}
	return hm.NewFnType(t, t, t, t)
}

func (o *gemm) InferShape(inputs ...gorgonia.DimSizer) (tensor.Shape, error) {
	// output is (m,n)
	m, err := inputs[0].DimSize(0)
	if err != nil {
		return nil, err
	}
	if o.transA {
		m, err = inputs[0].DimSize(1)
		if err != nil {
			return nil, err
		}
	}
	n, err := inputs[1].DimSize(1)
	if err != nil {
		return nil, err
	}
	if o.transB {
		n, err = inputs[1].DimSize(0)
		if err != nil {
			return nil, err
		}
	}
	return []int{m, n}, nil
}

func (o *gemm) Do(inputs ...gorgonia.Value) (gorgonia.Value, error) {
	return o.UsePreallocDo(nil, inputs...)
}

// UsePreallocDo lets the VM choose the memory of the result.
func (o *gemm) UsePreallocDo(prealloc gorgonia.Value, inputs ...gorgonia.Value) (gorgonia.Value, error) {
	if len(inputs) != 3 {
		return nil, fmt.Errorf("gemm: expected 3 inputs, got %d", len(inputs))
	}
	in := make([]*tensor.Dense, len(inputs))
	for i, v := range inputs {
		var err error
		if in[i], err = denseValue(v); err != nil {
			return nil, fmt.Errorf("gemm: %w", err)
		}
		if in[i].Dtype() != in[0].Dtype() {
			return nil, fmt.Errorf("gemm: inputs of types %v and %v", in[0].Dtype(), in[i].Dtype())
		}
	}
	shape, err := o.InferShape(in[0].Shape(), in[1].Shape())
	if err != nil {
		return nil, err
	}
	rowStride, colStride, err := biasStrides(in[2].Shape(), shape[0], shape[1])
	if err != nil {
		return nil, err
	}
	kA, kB := in[0].Shape()[1], in[1].Shape()[0]
	if o.transA {
		kA = in[0].Shape()[0]
	}
	if o.transB {
		kB = in[1].Shape()[1]
	}
	if kA != kB {
		return nil, fmt.Errorf("gemm: shapes %v and %v do not fit", in[0].Shape(), in[1].Shape())
	}
	out := reuse(prealloc, shape, in[0].Dtype())
	switch out.Dtype() {
	case tensor.Float32:
		o.product32.gemm(o, out.Float32s(), in[0].Float32s(), in[1].Float32s(), in[2].Float32s(), kA, shape[1], rowStride, colStride)
	case tensor.Float64:
		o.product64.gemm(o, out.Float64s(), in[0].Float64s(), in[1].Float64s(), in[2].Float64s(), kA, shape[1], rowStride, colStride)
	default:
		return nil, errors.New("gemm: type not handled")
	}
	return out, nil
}

// gemm sets out, which has n columns, to alpha * A' * B' + beta * C. A' has k.
func (p *product[T]) gemm(o *gemm, out, a, b, c []T, k, n, rowStride, colStride int) {
	if len(out) == 0 {
		return
	}
	if o.transA {
		a = transposed(a, len(out)/n)
	}
	switch {
	case !o.transB:
		p.mul(o.threads.count(), o.constant, out, a, b, k, n)
	case !o.constant:
		p.mul(o.threads.count(), false, out, a, transposed(b, k), k, n)
	default:
		if p.MatMul == nil {
			p.set(transposed(b, k), k, n)
		}
		p.Run(o.threads.count(), out, a)
	}

	alpha, beta := T(o.alpha), T(o.beta)
	if alpha == 1 && beta == 0 {
		return
	}
	for i := 0; i*n < len(out); i++ {
		row := out[i*n : (i+1)*n]
		if beta == 0 { // Whatever is in C, also NaN
			for j := range row {
				row[j] *= alpha
			}
			continue
		}
		for j := range row {
			row[j] = alpha*row[j] + beta*c[i*rowStride+j*colStride]
		}
	}
}

// transposed returns a copy of the matrix x, which has this many columns, with its
// rows and columns swapped.
func transposed[T any](x []T, cols int) []T {
	out := make([]T, len(x))
	if len(x) == 0 {
		return out
	}
	rows := len(x) / cols
	for i := 0; i < rows; i++ {
		for j, v := range x[i*cols : (i+1)*cols] {
			out[j*rows+i] = v
		}
	}
	return out
}

// biasStrides returns how far to move in the bias for each row and column of
// an (m, n) output. A dimension of 1 is broadcast, which is a stride of 0.
func biasStrides(shape tensor.Shape, m, n int) (row, col int, err error) {
	rows, cols := 1, 1
	switch len(shape) {
	case 1:
		cols = shape[0]
	case 2:
		rows, cols = shape[0], shape[1]
	default:
		return 0, 0, fmt.Errorf("gemm: bias of shape %v has too many dimensions", shape)
	}
	if (rows != 1 && rows != m) || (cols != 1 && cols != n) {
		return 0, 0, fmt.Errorf("gemm: bias of shape %v does not broadcast to (%d, %d)", shape, m, n)
	}
	if rows != 1 {
		row = cols
	}
	if cols != 1 {
		col = 1
	}
	return row, col, nil
}

func (o *gemm) WriteHash(h hash.Hash) {
	writeString(h, o)
}

func (o *gemm) Hashcode() uint32 {
	return hashString(o)
}

func (o *gemm) String() string {
	return fmt.Sprintf("gemm-%v-%v-%v-%v-%v", o.transA, o.transB, o.alpha, o.beta, o.constant)
}

// Compute Y = alpha * A' * B' + beta * C, where
//   - input tensor A has shape (M, K) or (K, M),
//   - input tensor B has shape (K, N) or (N, K),
//   - input tensor C is broadcastable to shape (M, N) (optional),
//   - output tensor Y has shape (M, N).
//
// A will be transposed before doing the computation if attribute transA is non-zero,
// same for B and transB.
// This operator supports unidirectional broadcasting
// (tensor C should be unidirectional broadcastable to tensor A * B);
//
// https://github.com/onnx/onnx/blob/master/docs/Operators.md#Gemm
func (o *gemm) apply(g *Graph, ns ...*Node) error {
	n := ns[0]
	children := getOrderedChildren(g.g, n)
	if len(children) < 2 || len(children) > 3 {
		return fmt.Errorf("gemm: expected 2 or 3 inputs, got %d", len(children))
	}
	a := children[0].gorgoniaNode
	b := children[1].gorgoniaNode

	var c *gorgonia.Node
	if len(children) == 3 {
		c = children[2].gorgoniaNode
		if len(c.Shape()) == 0 {
			var err error
			if c, err = gorgonia.Reshape(c, tensor.Shape{1}); err != nil {
				return err
			}
		}
	} else {
		// Create a zero bias tensor with shape (1,) - will be broadcast
		zeroBias := tensor.New(tensor.WithShape(1), tensor.WithBacking([]float32{0}))
		if a.Dtype() == gorgonia.Float64 {
			zeroBias = tensor.New(tensor.WithShape(1), tensor.WithBacking([]float64{0}))
		}
		c = gorgonia.NodeFromAny(g.exprgraph, zeroBias, gorgonia.WithName(getUniqNodeName("gemm_zero_bias")))
		// Set beta to 0 since we're using a dummy bias
		o.beta = 0
	}

	o.constant, o.threads = isConstNode(children[1]), g.threads
	var err error
	n.gorgoniaNode, err = gorgonia.ApplyOp(o, a, b, c)
	return err
}

func (o *gemm) init(op onnx.Operation) error {
	o.alpha = 1.0
	o.beta = 1.0
	if alpha, ok := op.Attributes["alpha"]; ok {
		if alpha, ok := alpha.(float32); ok {
			o.alpha = alpha
		} else {
			return errors.New("Gemm: alpha is not a float32")
		}
	}
	if beta, ok := op.Attributes["beta"]; ok {
		if beta, ok := beta.(float32); ok {
			o.beta = beta
		} else {
			return errors.New("Gemm: beta is not a float32")
		}
	}
	if transA, ok := op.Attributes["transA"]; ok {
		if transA, ok := transA.(int64); ok {
			if transA == 1 {
				o.transA = true
			}
		} else {
			return errors.New("Gemm: transA is not an int")
		}
	}
	if transB, ok := op.Attributes["transB"]; ok {
		if transB, ok := transB.(int64); ok {
			if transB == 1 {
				o.transB = true
			}
		} else {
			return errors.New("Gemm: transB is not an int")
		}
	}
	return nil
}
