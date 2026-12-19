package gorgonnx

import (
	"fmt"
	"hash"

	"github.com/chewxy/hm"
	"github.com/owulveryck/onnx-go/internal/kernel"
	"gorgonia.org/gorgonia"
	"gorgonia.org/tensor"
)

// applyArithmetic sets n to a op b if both are floating point. It reports false
// if they are not, or if both are scalars, which Gorgonia's own ops handle.
//
// Those ops need operands of the same shape, so broadcasting means making
// copies, even of a single number. This reads the operands where they are.
func applyArithmetic(g *Graph, op kernel.Binary, n *Node, children []*Node) (bool, error) {
	a, b := children[0].gorgoniaNode, children[1].gorgoniaNode
	dt := a.Dtype()
	if dt != b.Dtype() || (dt != tensor.Float32 && dt != tensor.Float64) || (a.Dims() == 0 && b.Dims() == 0) {
		return false, nil
	}
	out, err := gorgonia.ApplyOp(&arithmeticOp{op: op, dims: [2]int{a.Dims(), b.Dims()}, threads: g.threads}, a, b)
	if err != nil {
		return false, err
	}
	n.gorgoniaNode = out
	return true, nil
}

// arithmeticOp computes a op b with ONNX's broadcasting.
type arithmeticOp struct {
	pureOp
	newResult
	op      kernel.Binary
	dims    [2]int // of a and b
	threads *threads
}

func (o *arithmeticOp) Arity() int { return 2 }

func (o *arithmeticOp) Type() hm.Type {
	a := hm.TypeVariable('a')
	of := func(dims int) hm.Type {
		if dims == 0 {
			return a
		}
		return gorgonia.TensorType{Dims: dims, Of: a}
	}
	dims := o.dims[0]
	if o.dims[1] > dims {
		dims = o.dims[1]
	}
	return hm.NewFnType(of(o.dims[0]), of(o.dims[1]), of(dims))
}

func (o *arithmeticOp) InferShape(inputs ...gorgonia.DimSizer) (tensor.Shape, error) {
	a, okA := inputs[0].(tensor.Shape)
	b, okB := inputs[1].(tensor.Shape)
	if !okA || !okB {
		return nil, fmt.Errorf("%v: unexpected input shapes %v and %v", o, inputs[0], inputs[1])
	}
	shape, _, _, err := broadcastShapes(a, b)
	return shape, err
}

// broadcastShapes returns the shape of the result, and those of a and b with
// dimensions of 1 in front to have as many.
func broadcastShapes(a, b tensor.Shape) (shape, paddedA, paddedB tensor.Shape, err error) {
	rank := len(a)
	if len(b) > rank {
		rank = len(b)
	}
	pad := func(s tensor.Shape) tensor.Shape {
		padded := make(tensor.Shape, rank)
		for i := range padded {
			padded[i] = 1
		}
		copy(padded[rank-len(s):], s)
		return padded
	}
	shape, paddedA, paddedB = make(tensor.Shape, rank), pad(a), pad(b)
	for i := range shape {
		switch {
		case paddedA[i] == paddedB[i] || paddedB[i] == 1:
			shape[i] = paddedA[i]
		case paddedA[i] == 1:
			shape[i] = paddedB[i]
		default:
			return nil, nil, nil, fmt.Errorf("shapes %v and %v cannot be broadcast together", a, b)
		}
	}
	return shape, paddedA, paddedB, nil
}

func (o *arithmeticOp) Do(inputs ...gorgonia.Value) (gorgonia.Value, error) {
	return o.UsePreallocDo(nil, inputs...)
}

// UsePreallocDo lets the VM choose the memory of the result.
func (o *arithmeticOp) UsePreallocDo(prealloc gorgonia.Value, inputs ...gorgonia.Value) (gorgonia.Value, error) {
	a, err := denseValue(inputs[0])
	if err != nil {
		return nil, fmt.Errorf("%v: %w", o, err)
	}
	b, err := denseValue(inputs[1])
	if err != nil {
		return nil, fmt.Errorf("%v: %w", o, err)
	}
	if a.Dtype() != b.Dtype() {
		return nil, fmt.Errorf("%v: types %v and %v differ", o, a.Dtype(), b.Dtype())
	}
	shape, shapeA, shapeB, err := broadcastShapes(a.Shape(), b.Shape())
	if err != nil {
		return nil, fmt.Errorf("%v: %w", o, err)
	}
	out := reuse(prealloc, shape, a.Dtype())
	switch a.Dtype() {
	case tensor.Float32:
		kernel.Broadcast(o.threads.count(), o.op, out.Float32s(), a.Float32s(), b.Float32s(), shape, shapeA, shapeB)
	case tensor.Float64:
		kernel.Broadcast(o.threads.count(), o.op, out.Float64s(), a.Float64s(), b.Float64s(), shape, shapeA, shapeB)
	default:
		return nil, fmt.Errorf("%v: unsupported type %v", o, a.Dtype())
	}
	return out, nil
}

func (o *arithmeticOp) String() string        { return fmt.Sprintf("Arithmetic(%c, dims %v)", o.op, o.dims) }
func (o *arithmeticOp) WriteHash(h hash.Hash) { writeString(h, o) }
func (o *arithmeticOp) Hashcode() uint32      { return hashString(o) }
