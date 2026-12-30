package gorgonnx

import (
	"errors"
	"fmt"
	"hash"

	"github.com/chewxy/hm"
	"github.com/owulveryck/onnx-go"
	"github.com/owulveryck/onnx-go/internal/kernel"
	"gorgonia.org/gorgonia"
	"gorgonia.org/tensor"
)

// https://github.com/onnx/onnx/blob/main/docs/Operators.md#GlobalAveragePool

func init() {
	register("GlobalAveragePool", newGAP)
}

func newGAP() operator {
	return &gap{}
}

type gap struct{}

func (*gap) init(onnx.Operation) error {
	return nil
}

func (*gap) apply(gg *Graph, ns ...*Node) error {
	n := ns[0]
	children := getOrderedChildren(gg.g, n)
	if len(children) != 1 {
		return errors.New("GlobalAveragePool: bad arity")
	}
	input := children[0].gorgoniaNode
	if dims := input.Dims(); dims < 2 {
		return fmt.Errorf("GlobalAveragePool: unsupported input dimensions %d", dims)
	}
	if dt := input.Dtype(); dt != tensor.Float32 && dt != tensor.Float64 {
		return &onnx.ErrNotImplemented{
			Operator: "GlobalAveragePool",
			Message:  fmt.Sprintf("type %v is not supported", dt),
		}
	}
	var err error
	n.gorgoniaNode, err = gorgonia.ApplyOp(&globalAverageOp{threads: gg.threads}, input)
	return err
}

// globalAverageOp computes the average over all dimensions but the first two, which
// become 1. Of a matrix (N, C) it is that over C.
type globalAverageOp struct {
	pureOp
	newResult
	threads *threads
}

func (o *globalAverageOp) Arity() int { return 1 }

func (o *globalAverageOp) Type() hm.Type {
	a := hm.TypeVariable('a')
	return hm.NewFnType(a, a)
}

func (o *globalAverageOp) InferShape(inputs ...gorgonia.DimSizer) (tensor.Shape, error) {
	in, ok := inputs[0].(tensor.Shape)
	if !ok || len(in) < 2 {
		return nil, fmt.Errorf("%v: cannot reduce shape %v", o, inputs[0])
	}
	shape := in.Clone()
	for i := range shape {
		if i >= 2 || i == len(shape)-1 {
			shape[i] = 1
		}
	}
	return shape, nil
}

func (o *globalAverageOp) Do(inputs ...gorgonia.Value) (gorgonia.Value, error) {
	return o.UsePreallocDo(nil, inputs...)
}

// UsePreallocDo lets the VM choose the memory of the result.
func (o *globalAverageOp) UsePreallocDo(prealloc gorgonia.Value, inputs ...gorgonia.Value) (gorgonia.Value, error) {
	x, err := denseValue(inputs[0])
	if err != nil {
		return nil, fmt.Errorf("%v: %w", o, err)
	}
	shape, err := o.InferShape(x.Shape())
	if err != nil {
		return nil, err
	}
	out := reuse(prealloc, shape, x.Dtype())
	results := shape.TotalSize()
	if results == 0 {
		return out, nil
	}
	n := x.Shape().TotalSize() / results
	if n == 0 {
		return nil, fmt.Errorf("%v: no elements in shape %v", o, x.Shape())
	}
	switch x.Dtype() {
	case tensor.Float32:
		kernel.Mean(o.threads.count(), out.Float32s(), x.Float32s(), n)
	case tensor.Float64:
		kernel.Mean(o.threads.count(), out.Float64s(), x.Float64s(), n)
	default:
		return nil, fmt.Errorf("%v: unsupported type %v", o, x.Dtype())
	}
	return out, nil
}

func (o *globalAverageOp) String() string        { return "GlobalAveragePool" }
func (o *globalAverageOp) WriteHash(h hash.Hash) { writeString(h, o) }
func (o *globalAverageOp) Hashcode() uint32      { return hashString(o) }
