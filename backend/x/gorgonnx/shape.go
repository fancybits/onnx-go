package gorgonnx

import (
	"errors"
	"github.com/owulveryck/onnx-go"
	"gorgonia.org/gorgonia"
	"gorgonia.org/tensor"
)

func init() {
	register("Shape", func() operator { return new(shape) })
}

// shape returns the dimensions start (inclusive) to end (exclusive). Both
// count from the back when negative and are clamped to the rank.
type shape struct {
	start int
	end   *int // nil means up to the last dimension
}

// clampAxis resolves a possibly negative bound against rank.
func clampAxis(axis, rank int) int {
	if axis < 0 {
		axis += rank
	}
	if axis < 0 {
		return 0
	}
	if axis > rank {
		return rank
	}
	return axis
}

func (s *shape) apply(graph *Graph, nodes ...*Node) error {
	if len(nodes) != 1 {
		return errors.New("wrong number of input nodes")
	}
	children := getOrderedChildren(graph.g, nodes[0])
	err := checkCondition(children, 1)
	if err != nil {
		return err
	}
	shapeSlice := children[0].gorgoniaNode.Shape()
	start, end := clampAxis(s.start, len(shapeSlice)), len(shapeSlice)
	if s.end != nil {
		end = clampAxis(*s.end, len(shapeSlice))
	}
	if start > end {
		start = end
	}
	// ONNX expects shapes to be int64 tensors
	dims := make([]int64, 0, end-start)
	for _, v := range shapeSlice[start:end] {
		dims = append(dims, int64(v))
	}
	t := tensor.New(tensor.WithShape(len(dims)), tensor.WithBacking(dims))
	// Set both t (for immediate access in shape computations) and gorgoniaNode (for graph execution).
	// The result is unconditionally a compile-time constant: it is read off the
	// exprgraph's static shapes, which are fixed for the lifetime of a build.
	// Feeding a differently-shaped input requires Reset() and a rebuild, which
	// re-runs this operator.
	nodes[0].t = t
	nodes[0].constant = true
	nodes[0].gorgoniaNode = gorgonia.NodeFromAny(graph.exprgraph, t, gorgonia.WithName(getUniqNodeName("shape")))

	return nil
}

func (s *shape) init(o onnx.Operation) error {
	if start, ok := o.Attributes["start"]; ok {
		v, ok := start.(int64)
		if !ok {
			return errors.New("shape: start is not an int64")
		}
		s.start = int(v)
	}
	if end, ok := o.Attributes["end"]; ok {
		v, ok := end.(int64)
		if !ok {
			return errors.New("shape: end is not an int64")
		}
		e := int(v)
		s.end = &e
	}
	return nil
}
