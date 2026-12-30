package gorgonnx

import (
	"errors"
	"fmt"
	"hash"

	"github.com/chewxy/hm"
	"gorgonia.org/gorgonia"
	"gorgonia.org/tensor"
)

// result says where to find the value of a node after a run.
type result struct {
	node *Node
	from *gorgonia.Node

	// The value is in the memory of an input, as Reshape gives another view of what it
	// is given. The VM does not write there.
	inInput bool
}

// collectResults arranges for the values of the nodes to be available after a
// run. One that is an input of something else needs a copy: the VM may hand its
// memory to a later operation.
func (g *Graph) collectResults(nodes []*Node) error {
	g.results = make([]result, len(nodes))
	consumed := make([]bool, len(nodes))
	for i, n := range nodes {
		if n.gorgoniaNode == nil {
			return errors.New("root node is nil")
		}
		// Asked of the exprgraph rather than of g.g, as an operator such as
		// Identity gives two nodes the same gorgonia node. And before adding
		// any copy, which is itself a consumer.
		consumed[i] = n.operation != nil && g.exprgraph.To(n.gorgoniaNode.ID()).Len() > 0
	}
	for i, n := range nodes {
		g.results[i] = result{node: n, from: n.gorgoniaNode}
		if consumed[i] {
			var err error
			if g.results[i].from, err = gorgonia.ApplyOp(&copyOp{}, n.gorgoniaNode); err != nil {
				return err
			}
		}
	}
	return nil
}

// copyOp copies its input.
type copyOp struct {
	pureOp
}

func (c *copyOp) Arity() int { return 1 }

func (c *copyOp) Type() hm.Type {
	a := hm.TypeVariable('a')
	return hm.NewFnType(a, a)
}

func (c *copyOp) InferShape(inputs ...gorgonia.DimSizer) (tensor.Shape, error) {
	if inputs[0] == nil {
		return nil, fmt.Errorf("copy: infershape failed, nil shape")
	}
	return inputs[0].(tensor.Shape).Clone(), nil
}

func (c *copyOp) Do(inputs ...gorgonia.Value) (gorgonia.Value, error) {
	if _, ok := inputs[0].(*tensor.Dense); !ok {
		return gorgonia.CloneValue(inputs[0])
	}
	x, err := denseValue(inputs[0])
	if err != nil {
		return nil, fmt.Errorf("copy: %w", err)
	}
	return rowMajor(x)
}

func (c *copyOp) String() string        { return "Copy" }
func (c *copyOp) WriteHash(h hash.Hash) { writeString(h, c) }
func (c *copyOp) Hashcode() uint32      { return hashString(c) }
