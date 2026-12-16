package gorgonnx

import (
	"errors"
	"fmt"
	"hash"
	"hash/fnv"

	"github.com/chewxy/hm"
	"github.com/owulveryck/onnx-go"
	"gonum.org/v1/gonum/blas"
	"gonum.org/v1/gonum/blas/blas32"
	"gonum.org/v1/gonum/blas/blas64"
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
	alpha  float32 // Scalar multiplier for the product of input tensors A * B. default is 1.0
	beta   float32 // Scalar multiplier for input tensor C. default is 1.0
	transA bool    // Whether A should be transposed
	transB bool    // Whether B should be transposed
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
	if len(inputs) < 2 {
		return nil, errors.New("gemm: requires at least 2 inputs")
	}
	var a tensor.Tensor
	var ok bool
	if a, ok = inputs[0].(tensor.Tensor); !ok {
		return nil, errors.New("gemm: not a tensor")
	}
	switch a.Dtype() {
	case gorgonia.Float32:
		return o.do32(inputs...)
	case gorgonia.Float64:
		return o.do64(inputs...)
	default:
		return nil, errors.New("gemm: type not handled")
	}
}

func (o *gemm) do32(inputs ...gorgonia.Value) (gorgonia.Value, error) {
	a, b, c, err := gorgoniaValueToTensors(inputs...)
	if err != nil {
		return nil, err
	}

	s, err := o.InferShape(a.Shape(), b.Shape())
	if err != nil {
		return nil, err
	}
	m := s[0]
	n := s[1]

	// BLAS accumulates into its output, so the result starts out as the bias.
	// It must not be the bias tensor's own memory: that may be an initializer,
	// and the next run would add to this run's result.
	backend := make([]float32, m*n)
	beta := o.beta
	if c == nil {
		// No bias: nothing to add to the product.
		beta = 0
	} else {
		bias, ok := c.Data().([]float32)
		if !ok {
			return nil, fmt.Errorf("gemm: bias is %T, expected []float32", c.Data())
		}
		rowStride, colStride, err := biasStrides(c.Shape(), m, n)
		if err != nil {
			return nil, err
		}
		for i := 0; i < m; i++ {
			for j := 0; j < n; j++ {
				backend[i*n+j] = bias[i*rowStride+j*colStride]
			}
		}
	}

	transA := blas.NoTrans
	transB := blas.NoTrans
	if o.transA {
		transA = blas.Trans
	}
	if o.transB {
		transB = blas.Trans
	}
	blas32.Gemm(transA, transB, o.alpha,
		blas32.General{
			Rows:   a.Shape()[0],
			Cols:   a.Shape()[1],
			Stride: a.Strides()[0],
			Data:   a.Data().([]float32),
		},
		blas32.General{
			Rows:   b.Shape()[0],
			Cols:   b.Shape()[1],
			Stride: b.Strides()[0],
			Data:   b.Data().([]float32),
		},
		beta,
		blas32.General{
			Rows:   m,
			Cols:   n,
			Stride: n,
			Data:   backend,
		})
	return tensor.New(tensor.WithShape(m, n), tensor.WithBacking(backend)), nil
}
func (o *gemm) do64(inputs ...gorgonia.Value) (gorgonia.Value, error) {
	a, b, c, err := gorgoniaValueToTensors(inputs...)
	if err != nil {
		return nil, err
	}

	s, err := o.InferShape(a.Shape(), b.Shape())
	if err != nil {
		return nil, err
	}
	m := s[0]
	n := s[1]

	// BLAS accumulates into its output, so the result starts out as the bias.
	// It must not be the bias tensor's own memory: that may be an initializer,
	// and the next run would add to this run's result.
	backend := make([]float64, m*n)
	beta := float64(o.beta)
	if c == nil {
		// No bias: nothing to add to the product.
		beta = 0
	} else {
		bias, ok := c.Data().([]float64)
		if !ok {
			return nil, fmt.Errorf("gemm: bias is %T, expected []float64", c.Data())
		}
		rowStride, colStride, err := biasStrides(c.Shape(), m, n)
		if err != nil {
			return nil, err
		}
		for i := 0; i < m; i++ {
			for j := 0; j < n; j++ {
				backend[i*n+j] = bias[i*rowStride+j*colStride]
			}
		}
	}

	transA := blas.NoTrans
	transB := blas.NoTrans
	if o.transA {
		transA = blas.Trans
	}
	if o.transB {
		transB = blas.Trans
	}
	blas64.Gemm(transA, transB, float64(o.alpha),
		blas64.General{
			Rows:   a.Shape()[0],
			Cols:   a.Shape()[1],
			Stride: a.Strides()[0],
			Data:   a.Data().([]float64),
		},
		blas64.General{
			Rows:   b.Shape()[0],
			Cols:   b.Shape()[1],
			Stride: b.Strides()[0],
			Data:   b.Data().([]float64),
		},
		beta,
		blas64.General{
			Rows:   m,
			Cols:   n,
			Stride: n,
			Data:   backend,
		})

	return tensor.New(tensor.WithShape(m, n), tensor.WithBacking(backend)), nil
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

func gorgoniaValueToTensors(inputs ...gorgonia.Value) (tensor.Tensor, tensor.Tensor, tensor.Tensor, error) {
	var a, b, c tensor.Tensor
	var ok bool
	if a, ok = inputs[0].(tensor.Tensor); !ok {
		return nil, nil, nil, errors.New("gemm: input A is not a tensor")
	}
	if b, ok = inputs[1].(tensor.Tensor); !ok {
		return nil, nil, nil, errors.New("gemm: input B is not a tensor")
	}
	// C (bias) is optional
	if len(inputs) > 2 {
		if c, ok = inputs[2].(tensor.Tensor); !ok {
			return nil, nil, nil, errors.New("gemm: input C is not a tensor")
		}
	}
	return a, b, c, nil
}

func (*gemm) ReturnsPtr() bool {
	return true
}

func (*gemm) CallsExtern() bool {
	return false
}

func (*gemm) OverwritesInput() int {
	return -1
}

func (o *gemm) WriteHash(h hash.Hash) {
	fmt.Fprintf(h, "gemm-%v-%v-%v-%v", o.transA, o.transB, o.alpha, o.beta)
}

func (o *gemm) Hashcode() uint32 {
	h := fnv.New32a()
	o.WriteHash(h)
	return h.Sum32()
}

func (o *gemm) String() string {
	return fmt.Sprintf("gemm-%v-%v-%v-%v", o.transA, o.transB, o.alpha, o.beta)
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
