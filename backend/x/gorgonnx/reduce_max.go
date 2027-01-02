package gorgonnx

import (
	"math"

	"gorgonia.org/gorgonia"
)

// ReduceMax computes max(x) over the selected axes.
// https://github.com/onnx/onnx/blob/main/docs/Operators.md#ReduceMax

func init() {
	register("ReduceMax", func() operator {
		return &reducer{name: "ReduceMax", reduce: gorgonia.Max, ofNothing: math.Inf(-1), keepdims: true}
	})
}
