package gorgonnx

import (
	"errors"
	"fmt"
	"hash"

	"github.com/chewxy/hm"
	"github.com/owulveryck/onnx-go"
	"gorgonia.org/gorgonia"
	"gorgonia.org/tensor"
)

// Element-wise min and max of the input tensors, with Numpy-style broadcasting.
// https://github.com/onnx/onnx/blob/main/docs/Operators.md#Min
// https://github.com/onnx/onnx/blob/main/docs/Operators.md#Max

func init() {
	register("Min", func() operator { return &minMax{name: "Min"} })
	register("Max", func() operator { return &minMax{name: "Max", max: true} })
}

type minMax struct {
	name string
	max  bool
}

func (m *minMax) init(onnx.Operation) error { return nil }

func (m *minMax) apply(g *Graph, ns ...*Node) error {
	children := getOrderedChildren(g.g, ns[0])
	if err := checkMinimumCondition(children, 1); err != nil {
		return err
	}

	output := children[0].gorgoniaNode
	for _, child := range children[1:] {
		x, y, err := ggnBroadcast(output, child.gorgoniaNode)
		if err != nil {
			var notImpl *onnx.ErrNotImplemented
			if errors.As(err, &notImpl) {
				notImpl.Operator = m.name
			}
			return err
		}
		if output, err = gorgonia.ApplyOp(&minMaxOp{max: m.max}, x, y); err != nil {
			return err
		}
	}
	ns[0].gorgoniaNode = output
	return nil
}

// minMaxOp picks the smaller or the larger of two elements, and NaN if either
// of them is.
type minMaxOp struct {
	pureOp
	newResult
	max bool
}

func (m *minMaxOp) Arity() int { return 2 }

func (m *minMaxOp) Type() hm.Type {
	a := hm.TypeVariable('a')
	return hm.NewFnType(a, a, a)
}

func (m *minMaxOp) InferShape(inputs ...gorgonia.DimSizer) (tensor.Shape, error) {
	if inputs[0] == nil {
		return nil, fmt.Errorf("%v: infershape failed, nil shape", m)
	}
	x, okX := inputs[0].(tensor.Shape)
	y, okY := inputs[1].(tensor.Shape)
	if !okX || !okY || !sameDims(x, y) {
		return nil, fmt.Errorf("%v: shapes %v and %v differ", m, inputs[0], inputs[1])
	}
	return x.Clone(), nil
}

func (m *minMaxOp) Do(inputs ...gorgonia.Value) (gorgonia.Value, error) {
	return m.UsePreallocDo(nil, inputs...)
}

// UsePreallocDo lets the VM choose the memory of the result.
func (m *minMaxOp) UsePreallocDo(prealloc gorgonia.Value, inputs ...gorgonia.Value) (gorgonia.Value, error) {
	x, err := denseValue(inputs[0])
	if err != nil {
		return nil, fmt.Errorf("%v: %w", m, err)
	}
	y, err := denseValue(inputs[1])
	if err != nil {
		return nil, fmt.Errorf("%v: %w", m, err)
	}
	if x.Dtype() != y.Dtype() || !sameDims(x.Shape(), y.Shape()) {
		return nil, fmt.Errorf("%v: cannot compare %v%v with %v%v", m, x.Dtype(), x.Shape(), y.Dtype(), y.Shape())
	}
	out := reuse(prealloc, x.Shape(), x.Dtype())
	switch x.Dtype() {
	case tensor.Float32:
		pick(out.Float32s(), x.Float32s(), y.Float32s(), m.max)
	case tensor.Float64:
		pick(out.Float64s(), x.Float64s(), y.Float64s(), m.max)
	case tensor.Int32:
		pick(out.Int32s(), x.Int32s(), y.Int32s(), m.max)
	case tensor.Int64:
		pick(out.Int64s(), x.Int64s(), y.Int64s(), m.max)
	default:
		return nil, fmt.Errorf("%v: unsupported type %v", m, x.Dtype())
	}
	return out, nil
}

func pick[T float32 | float64 | int32 | int64](dst, x, y []T, max bool) {
	for i, a := range x {
		b := y[i]
		// a != a holds only for NaN.
		if a != a || (a < b) != max && a != b && b == b {
			dst[i] = a
		} else {
			dst[i] = b
		}
	}
}

func (m *minMaxOp) String() string {
	if m.max {
		return "Max"
	}
	return "Min"
}
func (m *minMaxOp) WriteHash(h hash.Hash) { writeString(h, m) }
func (m *minMaxOp) Hashcode() uint32      { return hashString(m) }
