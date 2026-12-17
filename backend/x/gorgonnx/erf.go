package gorgonnx

import (
	"fmt"

	"github.com/owulveryck/onnx-go"
	"github.com/owulveryck/onnx-go/internal/kernel"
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
	n.gorgoniaNode, err = gorgonia.ApplyOp(&elementwiseOp{name: "Erf", fill: fillErf, threads: g.threads}, children[0].gorgoniaNode)
	return err
}

func fillErf(threads int, out, x *tensor.Dense) error {
	switch x.Dtype() {
	case tensor.Float32:
		kernel.Erf(threads, out.Float32s(), x.Float32s())
	case tensor.Float64:
		kernel.Erf(threads, out.Float64s(), x.Float64s())
	default:
		return fmt.Errorf("unsupported type %v", x.Dtype())
	}
	return nil
}
