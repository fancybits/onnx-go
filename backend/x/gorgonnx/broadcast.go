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

func ggnReshapedBroadcast(a, b *gorgonia.Node) (*gorgonia.Node, *gorgonia.Node, error) {
	// The operand of lower rank is padded with leading dimensions of 1, so that
	// both have the same rank before the dimension-wise broadcast.
	reshapedA := a
	reshapedB := b
	var err error
	switch {
	case len(a.Shape()) == 0:
		reshapedA, err = padShape(a, len(b.Shape()))
	case len(b.Shape()) == 0:
		reshapedB, err = padShape(b, len(a.Shape()))
	case len(a.Shape()) == 1 && len(b.Shape()) != 1:
		reshapedA, err = padShape(a, len(b.Shape()))
	case len(a.Shape()) != 1 && len(b.Shape()) == 1:
		reshapedB, err = padShape(b, len(a.Shape()))
	case len(a.Shape()) == 2 && len(b.Shape()) == 2:
		// No reshaping needed, let Broadcast handle it
	case len(a.Shape()) == 3 && len(b.Shape()) == 3:
		// Same rank, let Broadcast handle dimension-wise broadcasting
	case len(a.Shape()) == 4 && len(b.Shape()) == 4:
		// Same rank, let Broadcast handle dimension-wise broadcasting
	case len(a.Shape()) == 3 && len(b.Shape()) == 4:
		reshapedA, err = gorgonia.Reshape(a, append([]int{1}, a.Shape()...))
	case len(a.Shape()) == 4 && len(b.Shape()) == 3:
		reshapedB, err = gorgonia.Reshape(b, append([]int{1}, b.Shape()...))
	case len(a.Shape()) == 3 && len(b.Shape()) == 2:
		// Reshape 2D to 3D by prepending a 1: (M, N) -> (1, M, N)
		reshapedB, err = gorgonia.Reshape(b, append([]int{1}, b.Shape()...))
	case len(a.Shape()) == 2 && len(b.Shape()) == 3:
		// Reshape 2D to 3D by prepending a 1: (M, N) -> (1, M, N)
		reshapedA, err = gorgonia.Reshape(a, append([]int{1}, a.Shape()...))
	default:
		return a, b, &onnx.ErrNotImplemented{
			Message: fmt.Sprintf("broadcast not yet implemented for shape %v, %v", a.Shape(), b.Shape()),
		}

	}
	if err != nil {
		return nil, nil, err
	}
	return gorgonia.Broadcast(reshapedA, reshapedB, getBroadcastPattern(reshapedA, reshapedB))
}

// padShape reshapes n to the given rank by prepending dimensions of 1. ONNX
// broadcasting aligns shapes on their trailing dimension, so where n's own
// dimensions land depends on the rank alone, never on the other operand's
// sizes.
func padShape(n *gorgonia.Node, rank int) (*gorgonia.Node, error) {
	shape := n.Shape()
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
