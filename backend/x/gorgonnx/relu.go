package gorgonnx

import (
	"fmt"

	"github.com/owulveryck/onnx-go"
	"github.com/owulveryck/onnx-go/internal/kernel"
	"gorgonia.org/gorgonia"
	"gorgonia.org/tensor"
)

// https://github.com/onnx/onnx/blob/main/docs/Operators.md#Relu
// https://github.com/onnx/onnx/blob/main/docs/Operators.md#LeakyRelu

func init() {
	register("Relu", func() operator { return &relu{} })
	register("LeakyRelu", func() operator { return &leakyRelu{} })
}

// newReluOp scales negative elements by alpha. gorgonia.Rectify multiplies by a
// mask of zeros and ones instead, which turns -Inf into NaN.
func newReluOp(alpha float32, t *threads) *elementwiseOp {
	return &elementwiseOp{
		name:    fmt.Sprintf("Relu(%v)", alpha),
		threads: t,
		fill: func(threads int, out, x *tensor.Dense) error {
			switch x.Dtype() {
			case tensor.Float32:
				leak(threads, out.Float32s(), x.Float32s(), alpha)
			case tensor.Float64:
				leak(threads, out.Float64s(), x.Float64s(), float64(alpha))
			case tensor.Int32:
				leak(threads, out.Int32s(), x.Int32s(), int32(alpha))
			case tensor.Int64:
				leak(threads, out.Int64s(), x.Int64s(), int64(alpha))
			default:
				return fmt.Errorf("unsupported type %v", x.Dtype())
			}
			return nil
		},
	}
}

func leak[T float32 | float64 | int32 | int64](threads int, dst, src []T, alpha T) {
	if alpha == 0 {
		switch src := any(src).(type) {
		case []float32:
			kernel.Relu(threads, any(dst).([]float32), src)
			return
		case []float64:
			kernel.Relu(threads, any(dst).([]float64), src)
			return
		}
	}
	kernel.Elementwise(threads, len(src), func(from, to int) { leakRange(dst[from:to], src[from:to], alpha) })
}

func leakRange[T float32 | float64 | int32 | int64](dst, src []T, alpha T) {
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
	n.gorgoniaNode, err = gorgonia.ApplyOp(newReluOp(alpha, g.threads), children[0].gorgoniaNode)
	return err
}
