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
	newResult
	// name identifies the op to Gorgonia (see hashString), so it has to
	// contain every parameter fill depends on.
	name string
	// fill writes to out, which has the shape and type of x, with up to the
	// given number of threads.
	fill    func(threads int, out, x *tensor.Dense) error
	threads *threads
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
	return e.UsePreallocDo(nil, inputs...)
}

// UsePreallocDo lets the VM choose the memory of the result.
func (e *elementwiseOp) UsePreallocDo(prealloc gorgonia.Value, inputs ...gorgonia.Value) (gorgonia.Value, error) {
	x, err := denseValue(inputs[0])
	if err != nil {
		return nil, fmt.Errorf("%v: %w", e, err)
	}
	out := reuse(prealloc, x.Shape(), x.Dtype())
	if err := e.fill(e.threads.count(), out, x); err != nil {
		return nil, fmt.Errorf("%v: %w", e, err)
	}
	return out, nil
}

func (e *elementwiseOp) String() string        { return e.name }
func (e *elementwiseOp) WriteHash(h hash.Hash) { writeString(h, e) }
func (e *elementwiseOp) Hashcode() uint32      { return hashString(e) }
