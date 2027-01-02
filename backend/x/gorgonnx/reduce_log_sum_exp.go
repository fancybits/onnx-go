package gorgonnx

import (
	"math"

	"github.com/owulveryck/onnx-go"
	"gorgonia.org/gorgonia"
	"gorgonia.org/tensor"
)

// ReduceLogSumExp computes log(sum(exp(x))) over the selected axes.
// https://github.com/onnx/onnx/blob/main/docs/Operators.md#ReduceLogSumExp

func init() {
	register("ReduceLogSumExp", newLogSumExp)
}

// logSumExp does not go through the shared pre/reduce/post pipeline, because
// evaluating exp(x) directly is not usable: float32 exp overflows above ~88
// and underflows to zero below ~-104, so the naive form returns NaN for the
// log-domain magnitudes this operator exists to handle -- log(sum(exp([-120,
// -121, -122]))) is about -119.6, not NaN.
//
// Shifting by the per-axis maximum first keeps every exponent in range and is
// exact: log(sum(exp(x))) == m + log(sum(exp(x-m))) for any m.
type logSumExp struct {
	reducer
}

func newLogSumExp() operator {
	return &logSumExp{
		reducer: reducer{
			name:     "ReduceLogSumExp",
			pre:      gorgonia.Exp,
			reduce:   gorgonia.Sum,
			post:     gorgonia.Log,
			keepdims: true,
		},
	}
}

func (r *logSumExp) apply(g *Graph, ns ...*Node) error {
	n := ns[0]
	children := getOrderedChildren(g.g, n)

	if len(children) < 1 || len(children) > 2 {
		return &onnx.ErrNotImplemented{
			Operator: r.name,
			Message:  "expected 1 or 2 inputs",
		}
	}

	input := children[0].gorgoniaNode
	inputShape := input.Shape()

	axes, err := r.resolveAxes(children, len(inputShape))
	if err != nil {
		return err
	}
	if len(axes) == 0 { // the exponential and the logarithm cancel out
		n.gorgoniaNode = input

		return nil
	}
	if inputShape.TotalSize() == 0 {
		return r.reducer.apply(g, ns...)
	}

	// The maximum along the reduced axes, in both shapes: collapsed to add
	// back at the end, and with the axes kept so it broadcasts against input.
	maxCollapsed := input
	for _, axis := range axes {
		if maxCollapsed, err = gorgonia.Max(maxCollapsed, axis); err != nil {
			return err
		}
	}
	// An infinite one can't be subtracted: Inf-Inf is NaN. With the largest finite
	// number instead the result is right.
	if maxCollapsed, err = clampFinite(g, maxCollapsed); err != nil {
		return err
	}
	maxKept, err := gorgonia.Reshape(maxCollapsed, keptShape(inputShape, axes))
	if err != nil {
		return err
	}

	maxFull, err := expandTo(maxKept, inputShape)
	if err != nil {
		return err
	}

	shifted, err := gorgonia.Sub(input, maxFull)
	if err != nil {
		return err
	}

	result, err := gorgonia.Exp(shifted)
	if err != nil {
		return err
	}
	for _, axis := range axes {
		if result, err = gorgonia.Sum(result, axis); err != nil {
			return err
		}
	}
	if result, err = gorgonia.Log(result); err != nil {
		return err
	}
	if result, err = gorgonia.Add(result, maxCollapsed); err != nil {
		return err
	}

	if r.keepdims {
		if result, err = gorgonia.Reshape(result, keptShape(inputShape, axes)); err != nil {
			return err
		}
	}

	n.gorgoniaNode = result

	return nil
}

// clampFinite replaces infinite elements by the largest finite ones. NaN stays.
func clampFinite(g *Graph, x *gorgonia.Node) (*gorgonia.Node, error) {
	var lowest, highest interface{}
	switch x.Dtype() {
	case tensor.Float32:
		lowest, highest = float32(-math.MaxFloat32), float32(math.MaxFloat32)
	case tensor.Float64:
		lowest, highest = -math.MaxFloat64, math.MaxFloat64
	default:
		return x, nil
	}
	for _, bound := range []interface{}{lowest, highest} {
		limit, err := expandTo(gorgonia.NodeFromAny(g.exprgraph, bound, gorgonia.WithName(getUniqNodeName("finite"))), x.Shape())
		if err != nil {
			return nil, err
		}
		if x, err = gorgonia.ApplyOp(&minMaxOp{max: bound == lowest}, x, limit); err != nil {
			return nil, err
		}
	}
	return x, nil
}
