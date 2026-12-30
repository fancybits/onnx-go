package gorgonnx

import (
	"gorgonia.org/gorgonia"
)

// https://github.com/onnx/onnx/blob/main/docs/Operators.md#Less

func init() {
	register("Less", newLess)
}

type less struct{ twoOperands }

func newLess() operator {
	return &less{}
}

func (l *less) apply(g *Graph, ns ...*Node) error {
	n := ns[0]
	children, err := l.operands(g, n)
	if err != nil {
		return err
	}

	// Handle broadcasting if needed
	a, b, err := broadcast(children[0], children[1])
	if err != nil {
		return err
	}

	// retSame=false means the result is a boolean tensor
	n.gorgoniaNode, err = gorgonia.Lt(a, b, false)
	return err
}
