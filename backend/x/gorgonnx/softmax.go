package gorgonnx

import (
	"errors"
	"fmt"

	"github.com/owulveryck/onnx-go"
	"gorgonia.org/gorgonia"
	"gorgonia.org/tensor"
)

type stableSoftmax struct {
	axis *int // nil when the model leaves it to the default
}

func init() {
	register("Softmax", newStableSoftmax)
}

func newStableSoftmax() operator {
	return &stableSoftmax{}
}

func (s *stableSoftmax) apply(g *Graph, ns ...*Node) error {
	n := ns[0]
	children := getOrderedChildren(g.g, n)
	err := checkCondition(children, 1)
	if err != nil {
		return err
	}
	x := children[0].gorgoniaNode
	rank := len(x.Shape())
	if x.Shape().TotalSize() == 0 {
		return (&identity{}).apply(g, ns...)
	}

	// Before opset 13 the axis only said where to split the shape in two, and
	// everything from there on was normalized together. Since then it names
	// the one dimension to normalize over.
	flatten := g.opsetBefore(13)
	axis := -1
	if flatten {
		axis = 1
	}
	if s.axis != nil {
		axis = *s.axis
	}
	if axis < -rank || axis >= rank {
		return fmt.Errorf("softmax: axis %d out of range for shape %v", axis, x.Shape())
	}
	if axis < 0 {
		axis += rank
	}

	if flatten || axis == rank-1 {
		n.gorgoniaNode, err = softmaxFrom(x, axis)
		return err
	}

	// Swapping two dimensions is its own inverse.
	perm := make([]int, rank)
	for i := range perm {
		perm[i] = i
	}
	perm[axis], perm[rank-1] = rank-1, axis
	if x, err = transposeNode(x, perm); err != nil {
		return err
	}
	if x, err = softmaxFrom(x, rank-1); err != nil {
		return err
	}
	n.gorgoniaNode, err = transposeNode(x, perm)
	return err
}

// softmaxFrom normalizes x over all of its dimensions from axis on, taken
// together.
func softmaxFrom(x *gorgonia.Node, axis int) (*gorgonia.Node, error) {
	shape := x.Shape()
	coerced, err := gorgonia.Reshape(x, []int{
		tensor.Shape(shape[:axis]).TotalSize(),
		tensor.Shape(shape[axis:]).TotalSize(),
	})
	if err != nil {
		return nil, err
	}
	stable, err := stabilizeNode(coerced)
	if err != nil {
		return nil, err
	}
	exp, err := gorgonia.Exp(stable)
	if err != nil {
		return nil, err
	}
	sum, err := gorgonia.Sum(exp, 1)
	if err != nil {
		return nil, err
	}
	if !sum.IsScalar() {
		if exp, sum, err = gorgonia.Broadcast(exp, sum, gorgonia.NewBroadcastPattern(nil, []byte{1})); err != nil {
			return nil, err
		}
	}
	out, err := gorgonia.HadamardDiv(exp, sum)
	if err != nil {
		return nil, err
	}
	return gorgonia.Reshape(out, shape)
}

func stabilizeNode(n *gorgonia.Node) (*gorgonia.Node, error) {
	if len(n.Shape()) != 2 {
		return nil, errors.New("can only stabilize a vector or a matrix")
	}

	var m1 *gorgonia.Node
	var err error

	if n.Shape()[0] == 1 {
		m1, err = gorgonia.Max(n)
	} else {
		m1, err = gorgonia.Max(n, 1)
	}

	if err != nil {
		return nil, err
	}

	a1, b1, err := gorgonia.Broadcast(n, m1, gorgonia.NewBroadcastPattern(nil, []byte{1}))
	if err != nil {
		return nil, err
	}
	return gorgonia.Sub(a1, b1)
}

func (s *stableSoftmax) init(o onnx.Operation) error {
	axis, ok := o.Attributes["axis"]
	if !ok {
		return nil
	}
	v, ok := axis.(int64)
	if !ok {
		return errors.New("softmax: axis is not an int64")
	}
	a := int(v)
	s.axis = &a
	return nil
}
