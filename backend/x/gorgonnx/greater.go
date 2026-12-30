package gorgonnx

import (
	"gorgonia.org/gorgonia"
)

// https://github.com/onnx/onnx/blob/main/docs/Operators.md#Greater

func init() {
	register("Greater", newGreater)
}

type greater struct{ twoOperands }

func newGreater() operator {
	return &greater{}
}

func (g *greater) apply(gg *Graph, ns ...*Node) error {
	n := ns[0]
	children, err := g.operands(gg, n)
	if err != nil {
		return err
	}

	// Handle broadcasting if needed
	a, b, err := broadcast(children[0], children[1])
	if err != nil {
		return err
	}

	// retSame=false means the result is a boolean tensor
	n.gorgoniaNode, err = gorgonia.Gt(a, b, false)
	return err
}
