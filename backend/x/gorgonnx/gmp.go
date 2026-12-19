package gorgonnx

import (
	"fmt"
	"hash"

	"github.com/chewxy/hm"
	"github.com/owulveryck/onnx-go"
	"github.com/owulveryck/onnx-go/internal/kernel"
	"gorgonia.org/gorgonia"
	"gorgonia.org/tensor"
)

// https://github.com/onnx/onnx/blob/main/docs/Operators.md#GlobalMaxPool

func init() {
	register("GlobalMaxPool", newGMP)
}

func newGMP() operator {
	return &gmp{}
}

type gmp struct{}

func (g *gmp) apply(gg *Graph, ns ...*Node) error {
	n := ns[0]
	children := getOrderedChildren(gg.g, n)
	if err := checkCondition(children, 1); err != nil {
		return err
	}

	input := children[0].gorgoniaNode
	shape := input.Shape()

	// GlobalMaxPool: max over all spatial dimensions (all dims except batch and channel)
	// Input shape: (N, C, D1, D2, ..., Dn)
	// Output shape: (N, C, 1, 1, ..., 1)
	if len(shape) < 3 {
		return fmt.Errorf("GlobalMaxPool: input must have at least 3 dimensions (N, C, spatial...)")
	}

	var err error
	n.gorgoniaNode, err = gorgonia.ApplyOp(&globalMaxOp{threads: gg.threads}, input)
	return err
}

func (*gmp) init(o onnx.Operation) error {
	return nil
}

// globalMaxOp computes the maximum over all dimensions but the first two, which
// become 1. It is NaN if one of the elements is.
type globalMaxOp struct {
	pureOp
	newResult
	threads *threads
}

func (o *globalMaxOp) Arity() int { return 1 }

func (o *globalMaxOp) Type() hm.Type {
	a := hm.TypeVariable('a')
	return hm.NewFnType(a, a)
}

func (o *globalMaxOp) InferShape(inputs ...gorgonia.DimSizer) (tensor.Shape, error) {
	in, ok := inputs[0].(tensor.Shape)
	if !ok || len(in) < 3 {
		return nil, fmt.Errorf("%v: cannot reduce shape %v", o, inputs[0])
	}
	shape := in.Clone()
	for i := range shape[2:] {
		shape[2+i] = 1
	}
	return shape, nil
}

func (o *globalMaxOp) Do(inputs ...gorgonia.Value) (gorgonia.Value, error) {
	return o.UsePreallocDo(nil, inputs...)
}

// UsePreallocDo lets the VM choose the memory of the result.
func (o *globalMaxOp) UsePreallocDo(prealloc gorgonia.Value, inputs ...gorgonia.Value) (gorgonia.Value, error) {
	x, err := denseValue(inputs[0])
	if err != nil {
		return nil, fmt.Errorf("%v: %w", o, err)
	}
	shape, err := o.InferShape(x.Shape())
	if err != nil {
		return nil, err
	}
	n := x.Shape()[2:].TotalSize()
	if n == 0 {
		return nil, fmt.Errorf("%v: no elements in shape %v", o, x.Shape())
	}
	out := reuse(prealloc, shape, x.Dtype())
	switch x.Dtype() {
	case tensor.Float32:
		kernel.Max(o.threads.count(), out.Float32s(), x.Float32s(), n)
	case tensor.Float64:
		kernel.Max(o.threads.count(), out.Float64s(), x.Float64s(), n)
	default:
		return nil, fmt.Errorf("%v: unsupported type %v", o, x.Dtype())
	}
	return out, nil
}

func (o *globalMaxOp) String() string        { return "GlobalMaxPool" }
func (o *globalMaxOp) WriteHash(h hash.Hash) { writeString(h, o) }
func (o *globalMaxOp) Hashcode() uint32      { return hashString(o) }
