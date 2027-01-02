package gorgonnx

import (
	"fmt"
	"hash"
	"hash/fnv"

	"github.com/chewxy/hm"
	"github.com/owulveryck/onnx-go"
	"gorgonia.org/gorgonia"
	"gorgonia.org/tensor"
)

// pureOp provides the parts of gorgonia.Op that are the same for every op that
// allocates its result and leaves its inputs alone.
//
// Writing to an input instead is not safe here, whatever OverwritesInput says:
// the input can be an initializer or the caller's own tensor, and the change
// then carries over into the next run.
type pureOp struct{}

func (pureOp) ReturnsPtr() bool     { return false }
func (pureOp) CallsExtern() bool    { return false }
func (pureOp) OverwritesInput() int { return -1 }

// newResult is for an op whose result never shares memory with its inputs and that
// has a UsePreallocDo. The VM then hands it memory to write to.
type newResult struct{}

func (newResult) OwnsResult() bool { return true }

// hashString hashes an op's String. Gorgonia merges nodes whose ops hash the
// same and whose inputs are the same, so the string has to contain every
// parameter the result depends on.
func hashString(op fmt.Stringer) uint32 {
	h := fnv.New32a()
	writeString(h, op)
	return h.Sum32()
}

func writeString(h hash.Hash, op fmt.Stringer) {
	fmt.Fprint(h, op.String())
}

// typeOf is the type of a node: that of its elements for a scalar.
func typeOf(dims int, elements hm.Type) hm.Type {
	if dims == 0 {
		return elements
	}
	return gorgonia.TensorType{Dims: dims, Of: elements}
}

// denseValue returns v as a dense tensor whose data is laid out contiguously
// in row-major order.
func denseValue(v gorgonia.Value) (*tensor.Dense, error) {
	switch v := v.(type) {
	case *tensor.Dense:
		if !isRowMajor(v) {
			return rowMajor(v)
		}
		return v, nil
	case gorgonia.Scalar:
		return tensor.New(tensor.FromScalar(v.Data())), nil
	}
	return nil, fmt.Errorf("expected a dense tensor, got %T", v)
}

// reuse returns prealloc, the memory the VM has for a result, if it is a tensor of
// this shape and type, and a new one if not. What is in it is undefined.
func reuse(prealloc gorgonia.Value, shape tensor.Shape, dt tensor.Dtype) *tensor.Dense {
	if t, ok := prealloc.(*tensor.Dense); ok && !t.RequiresIterator() && t.Dtype() == dt && sameDims(t.Shape(), shape) {
		return t
	}
	return newDense(shape, dt)
}

// newDense returns a tensor of zeros. The tensor package allocates one of strings as
// bytes, in which the garbage collector does not see them: it can free a string that
// only the tensor has.
func newDense(shape tensor.Shape, dt tensor.Dtype) *tensor.Dense {
	if n := shape.TotalSize(); dt == tensor.String && n > 0 {
		return tensor.New(tensor.WithShape(shape.Clone()...), tensor.WithBacking(make([]string, n)))
	}
	return tensor.New(tensor.WithShape(shape.Clone()...), tensor.Of(dt))
}

// setConstant makes n a compile-time constant holding t.
func (n *Node) setConstant(g *Graph, t tensor.Tensor, name string) {
	n.t = t
	n.constant = true
	n.gorgoniaNode = gorgonia.NodeFromAny(g.exprgraph, t, gorgonia.WithName(getUniqNodeName(name)))
}

// reshapeNodeTo sets n to child with another shape. Shape computations pass
// through here, so a constant stays one: a Reshape further down needs its value
// while the graph is being built.
func reshapeNodeTo(g *Graph, n, child *Node, shape tensor.Shape) error {
	if t, ok := constTensorFromNode(child).(*tensor.Dense); ok {
		dense, err := denseValue(t)
		if err != nil {
			return err
		}
		reshaped, err := rowMajor(dense)
		if err != nil {
			return err
		}
		if err := reshaped.Reshape(shape...); err != nil {
			return err
		}
		n.setConstant(g, reshaped, "reshape_const")
		return nil
	}
	var err error
	n.gorgoniaNode, err = gorgonia.Reshape(child.gorgoniaNode, shape)
	return err
}

// sameDims compares shapes dimension by dimension. tensor.Shape.Eq takes a
// vector and a one-column matrix for the same shape.
func sameDims(a, b tensor.Shape) bool {
	if len(a) != len(b) {
		return false
	}
	for i := range a {
		if a[i] != b[i] {
			return false
		}
	}
	return true
}

// intsAttribute returns a list attribute, or nil if the model does not set it.
func intsAttribute(o onnx.Operation, name string) ([]int, error) {
	attr, ok := o.Attributes[name]
	if !ok {
		return nil, nil
	}
	values, ok := attr.([]int64)
	if !ok {
		return nil, fmt.Errorf("%s: attribute %s is not a list of integers", o.Name, name)
	}
	ints := make([]int, len(values))
	for i, v := range values {
		ints[i] = int(v)
	}
	return ints, nil
}
