package gorgonnx

import (
	"fmt"

	"github.com/owulveryck/onnx-go"
	"gorgonia.org/gorgonia"
)

func broadcast(a, b *Node) (*gorgonia.Node, *gorgonia.Node, error) {
	return ggnBroadcast(a.gorgoniaNode, b.gorgoniaNode)
}

func ggnBroadcast(a, b *gorgonia.Node) (*gorgonia.Node, *gorgonia.Node, error) {
	if sameDim(a, b) {
		return a, b, nil
	}
	return ggnReshapedBroadcast(a, b)
}

// maxBroadcastDims is the highest rank gorgonia.BroadcastPattern can describe.
const maxBroadcastDims = 4

func ggnReshapedBroadcast(a, b *gorgonia.Node) (*gorgonia.Node, *gorgonia.Node, error) {
	rank := len(a.Shape())
	if len(b.Shape()) > rank {
		rank = len(b.Shape())
	}
	if rank > maxBroadcastDims {
		return a, b, &onnx.ErrNotImplemented{
			Message: fmt.Sprintf("broadcast not yet implemented for shape %v, %v", a.Shape(), b.Shape()),
		}
	}

	var err error
	if a, err = padShape(a, rank); err != nil {
		return nil, nil, err
	}
	if b, err = padShape(b, rank); err != nil {
		return nil, nil, err
	}
	return gorgonia.Broadcast(a, b, getBroadcastPattern(a, b))
}

// padShape reshapes n to the given rank by prepending dimensions of 1. ONNX
// broadcasting aligns shapes on their trailing dimension, so where n's own
// dimensions land depends on the rank alone, never on the other operand's
// sizes.
func padShape(n *gorgonia.Node, rank int) (*gorgonia.Node, error) {
	shape := n.Shape()
	if len(shape) == rank {
		return n, nil
	}
	padded := make([]int, rank)
	offset := rank - len(shape)
	for i := range padded {
		if i < offset {
			padded[i] = 1
		} else {
			padded[i] = shape[i-offset]
		}
	}
	return gorgonia.Reshape(n, padded)
}

func sameDim(a, b *gorgonia.Node) bool {
	if len(a.Shape()) != len(b.Shape()) {
		return false
	}
	for i := 0; i < len(a.Shape()); i++ {
		if a.Shape()[i] != b.Shape()[i] {
			return false
		}
	}
	return true
}

func getBroadcastPattern(a, b *gorgonia.Node) gorgonia.BroadcastPattern {
	var leftAxes, rightAxes []byte
	for i := 0; i < len(a.Shape()); i++ {
		switch {
		case a.Shape()[i] == 1 && b.Shape()[i] != 1:
			leftAxes = append(leftAxes, byte(i))
		case a.Shape()[i] != 1 && b.Shape()[i] == 1:
			rightAxes = append(rightAxes, byte(i))
		}
	}
	return gorgonia.NewBroadcastPattern(leftAxes, rightAxes)

}
