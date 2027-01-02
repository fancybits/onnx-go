package gorgonnx

import (
	"fmt"

	"github.com/owulveryck/onnx-go"
	"gorgonia.org/gorgonia"
	"gorgonia.org/tensor"
)

// twoOperands is what operators with two operands have in common.
type twoOperands struct {
	axis    int // of the first operand, where the dimensions of the second one start
	hasAxis bool
}

func (b *twoOperands) init(o onnx.Operation) error {
	*b = twoOperands{}
	if broadcast, _ := o.Attributes["broadcast"].(int64); broadcast == 0 {
		return nil
	}
	if v, ok := o.Attributes["axis"]; ok {
		axis, ok := v.(int64)
		if !ok {
			return fmt.Errorf("%s: attribute axis is not an integer", o.Name)
		}
		// Converters wrote -1 for the default, the last dimensions.
		b.axis, b.hasAxis = int(axis), axis != -1
	}
	return nil
}

// operands returns the two operands of n in shapes that align on their last
// dimensions. Models from before opset 7 can ask for another alignment.
func (b *twoOperands) operands(g *Graph, n *Node) ([]*Node, error) {
	children := getOrderedChildren(g.g, n)
	if err := checkCondition(children, 2); err != nil {
		return nil, err
	}
	if !b.hasAxis || !g.opsetBefore(7) {
		return children, nil
	}
	x, y := children[0].gorgoniaNode.Shape(), children[1].gorgoniaNode.Shape()
	after := len(x) - len(y) - b.axis
	if b.axis < 0 || after < 0 {
		return nil, fmt.Errorf("shapes %v and %v cannot be broadcast together at axis %d", x, y, b.axis)
	}
	if after == 0 || len(y) == 0 {
		return children, nil
	}
	shape := make(tensor.Shape, len(y)+after)
	for i := copy(shape, y); i < len(shape); i++ {
		shape[i] = 1
	}
	aligned := &Node{}
	if err := reshapeNodeTo(g, aligned, children[1], shape); err != nil {
		return nil, err
	}
	return []*Node{children[0], aligned}, nil
}

func broadcast(a, b *Node) (*gorgonia.Node, *gorgonia.Node, error) {
	return ggnBroadcast(a.gorgoniaNode, b.gorgoniaNode)
}

func ggnBroadcast(a, b *gorgonia.Node) (*gorgonia.Node, *gorgonia.Node, error) {
	shape, _, _, err := broadcastShapes(a.Shape(), b.Shape())
	if err != nil {
		return nil, nil, err
	}
	if a, err = expandTo(a, shape); err != nil {
		return nil, nil, err
	}
	if b, err = expandTo(b, shape); err != nil {
		return nil, nil, err
	}
	return a, b, nil
}
