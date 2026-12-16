package gorgonnx

import (
	"fmt"
	"hash"

	"github.com/chewxy/hm"
	"github.com/owulveryck/onnx-go"
	"gorgonia.org/gorgonia"
	"gorgonia.org/tensor"
)

// https://github.com/onnx/onnx/blob/main/docs/Operators.md#Relu
// https://github.com/onnx/onnx/blob/main/docs/Operators.md#LeakyRelu

func init() {
	register("Relu", func() operator { return &relu{} })
	register("LeakyRelu", func() operator { return &leakyRelu{} })
}

// reluOp scales negative elements by alpha. gorgonia.Rectify multiplies by a
// mask of zeros and ones instead, which turns -Inf into NaN.
type reluOp struct {
	pureOp
	alpha float32
}

func (r *reluOp) Arity() int { return 1 }

func (r *reluOp) Type() hm.Type {
	a := hm.TypeVariable('a')
	return hm.NewFnType(a, a)
}

func (r *reluOp) InferShape(inputs ...gorgonia.DimSizer) (tensor.Shape, error) {
	if inputs[0] == nil {
		return nil, fmt.Errorf("relu: infershape failed, nil shape")
	}
	return inputs[0].(tensor.Shape).Clone(), nil
}

func (r *reluOp) Do(inputs ...gorgonia.Value) (gorgonia.Value, error) {
	x, err := denseValue(inputs[0])
	if err != nil {
		return nil, fmt.Errorf("relu: %w", err)
	}
	return r.fill(tensor.New(tensor.WithShape(x.Shape().Clone()...), tensor.Of(x.Dtype())), x)
}

// UsePreallocDo lets the VM reuse the memory of the previous run.
func (r *reluOp) UsePreallocDo(prealloc gorgonia.Value, inputs ...gorgonia.Value) (gorgonia.Value, error) {
	out, ok := prealloc.(*tensor.Dense)
	if !ok || out.RequiresIterator() {
		return r.Do(inputs...)
	}
	x, err := denseValue(inputs[0])
	if err != nil {
		return nil, fmt.Errorf("relu: %w", err)
	}
	if out.Dtype() != x.Dtype() || !sameDims(out.Shape(), x.Shape()) {
		return r.Do(x)
	}
	return r.fill(out, x)
}

func (r *reluOp) fill(out, x *tensor.Dense) (gorgonia.Value, error) {
	switch x.Dtype() {
	case tensor.Float32:
		leak(out.Float32s(), x.Float32s(), r.alpha)
	case tensor.Float64:
		leak(out.Float64s(), x.Float64s(), float64(r.alpha))
	case tensor.Int32:
		leak(out.Int32s(), x.Int32s(), int32(r.alpha))
	case tensor.Int64:
		leak(out.Int64s(), x.Int64s(), int64(r.alpha))
	default:
		return nil, fmt.Errorf("relu: unsupported type %v", x.Dtype())
	}
	return out, nil
}

func leak[T float32 | float64 | int32 | int64](dst, src []T, alpha T) {
	dst = dst[:len(src)]
	if alpha == 0 {
		// Separate because 0 * -Inf is NaN.
		for i, v := range src {
			if v < 0 {
				v = 0
			}
			dst[i] = v
		}
		return
	}
	for i, v := range src {
		if v < 0 {
			v *= alpha
		}
		dst[i] = v
	}
}

func (r *reluOp) String() string        { return fmt.Sprintf("Relu(%v)", r.alpha) }
func (r *reluOp) WriteHash(h hash.Hash) { writeString(h, r) }
func (r *reluOp) Hashcode() uint32      { return hashString(r) }

type relu struct{}

func (*relu) init(onnx.Operation) error { return nil }

func (*relu) apply(g *Graph, ns ...*Node) error {
	return applyRelu(g, ns[0], 0)
}

type leakyRelu struct {
	alpha float32
}

func (l *leakyRelu) init(o onnx.Operation) error {
	l.alpha = 0.01
	if attr, ok := o.Attributes["alpha"]; ok {
		if l.alpha, ok = attr.(float32); !ok {
			return fmt.Errorf("leakyrelu: alpha is not a float32")
		}
	}
	return nil
}

func (l *leakyRelu) apply(g *Graph, ns ...*Node) error {
	return applyRelu(g, ns[0], l.alpha)
}

func applyRelu(g *Graph, n *Node, alpha float32) error {
	children := getOrderedChildren(g.g, n)
	if err := checkCondition(children, 1); err != nil {
		return err
	}
	var err error
	n.gorgoniaNode, err = gorgonia.ApplyOp(&reluOp{alpha: alpha}, children[0].gorgoniaNode)
	return err
}
