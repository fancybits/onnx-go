package gorgonnx

import (
	"github.com/owulveryck/onnx-go"
	"gorgonia.org/tensor"
)

// https://github.com/onnx/onnx/blob/main/docs/Operators.md#Size

func init() {
	register("Size", newSize)
}

func newSize() operator {
	return &sizeOp{}
}

type sizeOp struct{}

func (s *sizeOp) apply(g *Graph, ns ...*Node) error {
	n := ns[0]
	children := getOrderedChildren(g.g, n)
	if err := checkCondition(children, 1); err != nil {
		return err
	}

	input := children[0]

	// Get the shape of the input
	var shape tensor.Shape
	if input.gorgoniaNode != nil {
		shape = input.gorgoniaNode.Shape()
	} else if input.t != nil {
		shape = input.t.Shape()
	}

	// Calculate total size
	totalSize := int64(shape.TotalSize())

	// Like Shape, the result is unconditionally a compile-time constant: it is
	// derived from the input's static shape, which is fixed per graph build.
	n.setConstant(g, tensor.New(tensor.FromScalar(totalSize)), "size")
	return nil
}

func (s *sizeOp) init(o onnx.Operation) error {
	return nil
}
