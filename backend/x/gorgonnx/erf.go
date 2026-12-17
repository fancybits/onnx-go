package gorgonnx

import (
	"fmt"
	"math"

	"github.com/owulveryck/onnx-go"
	"gorgonia.org/gorgonia"
	"gorgonia.org/tensor"
)

// https://github.com/onnx/onnx/blob/main/docs/Operators.md#Erf

func init() {
	register("Erf", func() operator { return &erf{} })
}

type erf struct{}

func (*erf) init(onnx.Operation) error { return nil }

func (*erf) apply(g *Graph, ns ...*Node) error {
	n := ns[0]
	children := getOrderedChildren(g.g, n)
	if err := checkCondition(children, 1); err != nil {
		return err
	}
	var err error
	n.gorgoniaNode, err = gorgonia.ApplyOp(&elementwiseOp{name: "Erf", fill: fillErf}, children[0].gorgoniaNode)
	return err
}

func fillErf(out, x *tensor.Dense) error {
	switch x.Dtype() {
	case tensor.Float32:
		dst := out.Float32s()
		for i, v := range x.Float32s() {
			dst[i] = float32(math.Erf(float64(v)))
		}
	case tensor.Float64:
		dst := out.Float64s()
		for i, v := range x.Float64s() {
			dst[i] = math.Erf(v)
		}
	default:
		return fmt.Errorf("unsupported type %v", x.Dtype())
	}
	return nil
}
