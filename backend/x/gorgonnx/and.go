package gorgonnx

import (
	"encoding/binary"
	"fmt"
	"hash"
	"hash/fnv"

	"github.com/chewxy/hm"
	"github.com/owulveryck/onnx-go"
	"gorgonia.org/gorgonia"
	"gorgonia.org/tensor"
)

// https://github.com/onnx/onnx/blob/main/docs/Operators.md#And

func init() {
	register("And", newAnd)
}

type andOp struct{}

func (a *andOp) Arity() int { return 2 }

func (a *andOp) Type() hm.Type {
	t := hm.TypeVariable('a')
	return hm.NewFnType(t, t, t)
}

func (a *andOp) InferShape(inputs ...gorgonia.DimSizer) (tensor.Shape, error) {
	if inputs[0] == nil {
		return nil, fmt.Errorf("and: infershape failed, nil shape")
	}
	return inputs[0].(tensor.Shape).Clone(), nil
}

func (a *andOp) Do(inputs ...gorgonia.Value) (gorgonia.Value, error) {
	if len(inputs) != 2 {
		return nil, fmt.Errorf("and: expected 2 inputs, got %d", len(inputs))
	}
	x, err := denseValue(inputs[0])
	if err != nil {
		return nil, fmt.Errorf("and: %w", err)
	}
	y, err := denseValue(inputs[1])
	if err != nil {
		return nil, fmt.Errorf("and: %w", err)
	}
	if x.Dtype() != tensor.Bool || y.Dtype() != tensor.Bool {
		return nil, fmt.Errorf("and: expected bool tensors, got %v and %v", x.Dtype(), y.Dtype())
	}
	if !x.Shape().Eq(y.Shape()) {
		return nil, fmt.Errorf("and: shape mismatch %v vs %v", x.Shape(), y.Shape())
	}

	result := newDense(x.Shape(), tensor.Bool)
	var data [3][]bool
	for i, t := range []*tensor.Dense{result, x, y} {
		e, err := elements(t)
		if err != nil {
			return nil, fmt.Errorf("and: %w", err)
		}
		data[i] = e.([]bool)
	}
	for i := range data[0] {
		data[0][i] = data[1][i] && data[2][i]
	}
	return result, nil
}

func (a *andOp) ReturnsPtr() bool     { return false }
func (a *andOp) CallsExtern() bool    { return false }
func (a *andOp) OverwritesInput() int { return -1 }

func (a *andOp) WriteHash(h hash.Hash) {
	binary.Write(h, binary.LittleEndian, []byte("and"))
}

func (a *andOp) Hashcode() uint32 {
	h := fnv.New32a()
	a.WriteHash(h)
	return h.Sum32()
}

func (a *andOp) String() string { return "And" }

type and struct{}

func newAnd() operator {
	return &and{}
}

func (a *and) apply(g *Graph, ns ...*Node) error {
	n := ns[0]
	children := getOrderedChildren(g.g, n)
	err := checkCondition(children, 2)
	if err != nil {
		return err
	}

	x, y, err := broadcast(children[0], children[1])
	if err != nil {
		return err
	}

	n.gorgoniaNode, err = gorgonia.ApplyOp(&andOp{}, x, y)
	return err
}

func (a *and) init(o onnx.Operation) error {
	return nil
}
