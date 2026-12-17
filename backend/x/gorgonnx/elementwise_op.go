package gorgonnx

import (
	"fmt"
	"hash"

	"github.com/chewxy/hm"
	"gorgonia.org/gorgonia"
	"gorgonia.org/tensor"
)

// elementwiseOp computes each element of its result from the same element of
// its one input.
type elementwiseOp struct {
	pureOp
	// name identifies the op to Gorgonia (see hashString), so it has to
	// contain every parameter fill depends on.
	name string
	// fill writes to out, which has the shape and type of x.
	fill func(out, x *tensor.Dense) error
}

func (e *elementwiseOp) Arity() int { return 1 }

func (e *elementwiseOp) Type() hm.Type {
	a := hm.TypeVariable('a')
	return hm.NewFnType(a, a)
}

func (e *elementwiseOp) InferShape(inputs ...gorgonia.DimSizer) (tensor.Shape, error) {
	if inputs[0] == nil {
		return nil, fmt.Errorf("%v: infershape failed, nil shape", e)
	}
	return inputs[0].(tensor.Shape).Clone(), nil
}

func (e *elementwiseOp) Do(inputs ...gorgonia.Value) (gorgonia.Value, error) {
	x, err := denseValue(inputs[0])
	if err != nil {
		return nil, fmt.Errorf("%v: %w", e, err)
	}
	return e.run(tensor.New(tensor.WithShape(x.Shape().Clone()...), tensor.Of(x.Dtype())), x)
}

// UsePreallocDo lets the VM reuse the memory of the previous run.
func (e *elementwiseOp) UsePreallocDo(prealloc gorgonia.Value, inputs ...gorgonia.Value) (gorgonia.Value, error) {
	out, ok := prealloc.(*tensor.Dense)
	if !ok || out.RequiresIterator() {
		return e.Do(inputs...)
	}
	x, err := denseValue(inputs[0])
	if err != nil {
		return nil, fmt.Errorf("%v: %w", e, err)
	}
	if out.Dtype() != x.Dtype() || !sameDims(out.Shape(), x.Shape()) {
		return e.Do(x)
	}
	return e.run(out, x)
}

func (e *elementwiseOp) run(out, x *tensor.Dense) (gorgonia.Value, error) {
	if err := e.fill(out, x); err != nil {
		return nil, fmt.Errorf("%v: %w", e, err)
	}
	return out, nil
}

func (e *elementwiseOp) String() string        { return e.name }
func (e *elementwiseOp) WriteHash(h hash.Hash) { writeString(h, e) }
func (e *elementwiseOp) Hashcode() uint32      { return hashString(e) }
