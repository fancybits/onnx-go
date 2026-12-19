package gorgonnx

import (
	"errors"
	"fmt"
	"hash"
	"math"

	"github.com/chewxy/hm"
	"github.com/owulveryck/onnx-go"
	"gorgonia.org/gorgonia"
	"gorgonia.org/tensor"
)

// https://github.com/onnx/onnx/blob/main/docs/Operators.md#BatchNormalization

func init() {
	register("BatchNormalization", newBatchNorm)
}

func newBatchNorm() operator {
	return &batchnorm{}
}

type batchnorm struct {
	epsilon float32
}

func (b *batchnorm) init(o onnx.Operation) error {
	b.epsilon = 1e-5
	if e, ok := o.Attributes["epsilon"]; ok {
		if b.epsilon, ok = e.(float32); !ok {
			return errors.New("batchnorm: epsilon is not a float32")
		}
	}
	// momentum only matters for training.
	if v, ok := o.Attributes["training_mode"].(int64); ok && v != 0 {
		return &onnx.ErrNotImplemented{
			Operator:       "BatchNormalization",
			AttributeName:  "training_mode",
			AttributeValue: v,
			Message:        "only inference is supported",
		}
	}
	return nil
}

func (b *batchnorm) apply(g *Graph, ns ...*Node) error {
	n := ns[0]
	children := getOrderedChildren(g.g, n)
	if err := checkCondition(children, 5); err != nil {
		return err
	}
	inputs := make(gorgonia.Nodes, len(children))
	for i, child := range children {
		inputs[i] = child.gorgoniaNode
	}
	rank := inputs[0].Dims()
	if rank < 2 {
		return fmt.Errorf("batchnorm: input of shape %v has no channels", inputs[0].Shape())
	}
	channels := inputs[0].Shape()[1]
	for _, param := range inputs[1:] {
		if s := param.Shape(); len(s) != 1 || s[0] != channels {
			return fmt.Errorf("batchnorm: parameter of shape %v does not fit %d channels", s, channels)
		}
	}
	var err error
	n.gorgoniaNode, err = gorgonia.ApplyOp(&batchnormOp{epsilon: b.epsilon, rank: rank}, inputs...)
	return err
}

// batchnormOp computes scale*(x-mean)/sqrt(variance+epsilon) + bias per
// channel. Its inputs are x, scale, bias, mean and variance.
type batchnormOp struct {
	pureOp
	newResult
	epsilon float32
	rank    int // of x
}

func (b *batchnormOp) Arity() int { return 5 }

func (b *batchnormOp) Type() hm.Type {
	a := hm.TypeVariable('a')
	x := gorgonia.TensorType{Dims: b.rank, Of: a}
	param := gorgonia.TensorType{Dims: 1, Of: a}
	return hm.NewFnType(x, param, param, param, param, x)
}

func (b *batchnormOp) InferShape(inputs ...gorgonia.DimSizer) (tensor.Shape, error) {
	x, ok := inputs[0].(tensor.Shape)
	if !ok {
		return nil, errors.New("batchnorm: infershape failed, nil shape")
	}
	return x.Clone(), nil
}

func (b *batchnormOp) Do(inputs ...gorgonia.Value) (gorgonia.Value, error) {
	return b.UsePreallocDo(nil, inputs...)
}

// UsePreallocDo lets the VM choose the memory of the result.
func (b *batchnormOp) UsePreallocDo(prealloc gorgonia.Value, inputs ...gorgonia.Value) (gorgonia.Value, error) {
	if len(inputs) != b.Arity() {
		return nil, fmt.Errorf("batchnorm: expected %d inputs, got %d", b.Arity(), len(inputs))
	}
	in := make([]*tensor.Dense, len(inputs))
	for i, v := range inputs {
		var err error
		if in[i], err = denseValue(v); err != nil {
			return nil, fmt.Errorf("batchnorm: %w", err)
		}
		if in[i].Dtype() != in[0].Dtype() {
			return nil, fmt.Errorf("batchnorm: mixed types %v and %v", in[0].Dtype(), in[i].Dtype())
		}
	}
	x := in[0]
	if x.Dims() < 2 {
		return nil, fmt.Errorf("batchnorm: input of shape %v has no channels", x.Shape())
	}
	channels := x.Shape()[1]
	for _, param := range in[1:] {
		if param.Shape().TotalSize() != channels {
			return nil, fmt.Errorf("batchnorm: parameter of shape %v does not fit %d channels", param.Shape(), channels)
		}
	}
	out := reuse(prealloc, x.Shape(), x.Dtype())
	plane := 1
	for _, d := range x.Shape()[2:] {
		plane *= d
	}
	switch x.Dtype() {
	case tensor.Float32:
		normalize(out.Float32s(), x.Float32s(), in[1].Float32s(), in[2].Float32s(), in[3].Float32s(), in[4].Float32s(), b.epsilon, plane)
	case tensor.Float64:
		normalize(out.Float64s(), x.Float64s(), in[1].Float64s(), in[2].Float64s(), in[3].Float64s(), in[4].Float64s(), float64(b.epsilon), plane)
	default:
		return nil, fmt.Errorf("batchnorm: unsupported type %v", x.Dtype())
	}
	return out, nil
}

// normalize handles x one channel of one batch item at a time, each of which is
// plane elements.
func normalize[T float32 | float64](dst, x, scale, bias, mean, variance []T, epsilon T, plane int) {
	for start := 0; start < len(x); start += plane {
		c := start / plane % len(mean)
		deviation := T(math.Sqrt(float64(variance[c] + epsilon)))
		for i := start; i < start+plane; i++ {
			dst[i] = scale[c]*((x[i]-mean[c])/deviation) + bias[c]
		}
	}
}

func (b *batchnormOp) String() string {
	return fmt.Sprintf("BatchNormalization(%v)", b.epsilon)
}
func (b *batchnormOp) WriteHash(h hash.Hash) { writeString(h, b) }
func (b *batchnormOp) Hashcode() uint32      { return hashString(b) }
