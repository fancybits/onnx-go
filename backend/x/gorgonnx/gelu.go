package gorgonnx

import (
	"fmt"
	"math"

	"github.com/owulveryck/onnx-go"
	"github.com/owulveryck/onnx-go/internal/kernel"
	"gorgonia.org/gorgonia"
	"gorgonia.org/tensor"
)

// Models before operator set 20 have no operator for the GELU and spell it out:
//
//	x * (Erf(x / sqrt(2)) + 1) * 0.5
//
// Computed one by one, each of those passes over all of x in memory. This finds
// them so that they can be computed together.

// findGelus returns the nodes that are a GELU with the node it is of, and the
// nodes that are part of one and not needed for anything else.
func (g *Graph) findGelus() (gelus map[*Node]*Node, parts map[*Node]bool) {
	gelus, parts = make(map[*Node]*Node), make(map[*Node]bool)
	for _, group := range g.groups {
		for _, n := range group {
			// The body of a loop can use any value, and nothing here says which.
			if isDefaultOp(n, "Loop") || isDefaultOp(n, "If") || isDefaultOp(n, "Scan") {
				return nil, nil
			}
		}
	}
	for _, group := range g.groups {
		if x, inner := g.matchGelu(group[0]); x != nil {
			gelus[group[0]] = x
			for _, n := range inner {
				parts[n] = true
			}
		}
	}
	return gelus, parts
}

func isDefaultOp(n *Node, name string) bool {
	return n.operation != nil && n.operation.Name == name &&
		onnx.NormalizeOpsetDomain(n.operation.Domain) == onnx.DefaultOpsetDomain
}

// matchGelu returns what n is the GELU of and the nodes in between, or nil.
func (g *Graph) matchGelu(n *Node) (x *Node, inner []*Node) {
	if !isDefaultOp(n, "Mul") {
		return nil, nil
	}
	// The product of three factors, in any order.
	var factors []*Node
	var collect func(n *Node)
	collect = func(n *Node) {
		for _, c := range getOrderedChildren(g.g, n) {
			if isDefaultOp(c, "Mul") && g.onlyFor(c) {
				inner = append(inner, c)
				collect(c)
			} else {
				factors = append(factors, c)
			}
		}
	}
	collect(n)
	if len(factors) != 3 {
		return nil, nil
	}
	var sum, half *Node
	for _, f := range factors {
		switch {
		case half == nil && isScalar(f, 0.5):
			half = f
		case sum == nil && isDefaultOp(f, "Add") && g.onlyFor(f):
			sum = f
		default:
			x = f
		}
	}
	if sum == nil || half == nil || x == nil {
		return nil, nil
	}
	erf := g.operand(sum, 1)
	if erf == nil || !isDefaultOp(erf, "Erf") || !g.onlyFor(erf) {
		return nil, nil
	}
	arg := getOrderedChildren(g.g, erf)
	if len(arg) != 1 || !g.onlyFor(arg[0]) {
		return nil, nil
	}
	scaled := arg[0]
	switch {
	case isDefaultOp(scaled, "Mul"):
		if g.operand(scaled, 1/math.Sqrt2) != x {
			return nil, nil
		}
	case isDefaultOp(scaled, "Div"):
		c := getOrderedChildren(g.g, scaled)
		if len(c) != 2 || c[0] != x || !isScalar(c[1], math.Sqrt2) {
			return nil, nil
		}
	default:
		return nil, nil
	}
	return x, append(inner, sum, erf, scaled)
}

// onlyFor reports whether the value of n is an operand of one node and nothing
// else.
func (g *Graph) onlyFor(n *Node) bool {
	return !n.output && g.g.To(n.ID()).Len() == 1
}

// operand returns the other operand of n if one is the number v, or nil.
func (g *Graph) operand(n *Node, v float64) *Node {
	c := getOrderedChildren(g.g, n)
	switch {
	case len(c) != 2:
		return nil
	case isScalar(c[1], v):
		return c[0]
	case isScalar(c[0], v):
		return c[1]
	}
	return nil
}

// isScalar reports whether n is a constant without dimensions that is v, as
// exactly as a float32 can be.
func isScalar(n *Node, v float64) bool {
	t := constTensorFromNode(n)
	if t == nil && isDefaultOp(n, "Constant") {
		t, _ = n.operation.Attributes["value"].(tensor.Tensor)
	}
	if t == nil || t.Dims() != 0 {
		return false
	}
	var got float64
	switch x := t.ScalarValue().(type) {
	case float32:
		got = float64(x)
	case float64:
		got = x
	default:
		return false
	}
	return math.Abs(got-v) <= 1e-7*v
}

func (g *Graph) applyGelu(n, x *Node) error {
	var err error
	n.gorgoniaNode, err = gorgonia.ApplyOp(&elementwiseOp{name: "Gelu", fill: fillGelu, threads: g.threads}, x.gorgoniaNode)
	return err
}

func fillGelu(threads int, out, x *tensor.Dense) error {
	switch x.Dtype() {
	case tensor.Float32:
		kernel.Gelu(threads, out.Float32s(), x.Float32s())
	case tensor.Float64:
		kernel.Gelu(threads, out.Float64s(), x.Float64s())
	default:
		return fmt.Errorf("unsupported type %v", x.Dtype())
	}
	return nil
}
