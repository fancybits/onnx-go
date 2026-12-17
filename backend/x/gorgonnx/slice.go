package gorgonnx

import (
	"fmt"
	"hash"

	"github.com/chewxy/hm"
	"github.com/owulveryck/onnx-go"
	"gorgonia.org/gorgonia"
	"gorgonia.org/tensor"
)

// https://github.com/onnx/onnx/blob/main/docs/Operators.md#Slice
// ONNX Opset 10+: starts, ends, axes, steps are inputs (not attributes)

func init() {
	register("Slice", newSlice)
}

// sliceParam holds normalized parameters for one axis
type sliceParam struct {
	start, end, step int64
}

// normalizeSliceParam normalizes start/end/step for a given dimension size
func normalizeSliceParam(start, end, step, dimSize int64) sliceParam {
	if step == 0 {
		step = 1
	}

	// Handle negative indices
	if start < 0 {
		start = dimSize + start
	}
	if end < 0 {
		end = dimSize + end
	}

	if dimSize == 0 {
		return sliceParam{0, 0, step}
	}

	// Clamp indices based on step direction
	if step > 0 {
		start = clamp(start, 0, dimSize)
		end = clamp(end, 0, dimSize)
	} else {
		start = clamp(start, 0, dimSize-1)
		end = clamp(end, -1, dimSize-1)
	}

	return sliceParam{start, end, step}
}

// sliceSize calculates the output size for a slice
func (p sliceParam) size() int {
	var size int64
	if p.step > 0 {
		size = (p.end - p.start + p.step - 1) / p.step
	} else {
		size = (p.start - p.end - p.step - 1) / (-p.step)
	}
	if size < 0 {
		return 0
	}
	return int(size)
}

func clamp(v, min, max int64) int64 {
	if v < min {
		return min
	}
	if v > max {
		return max
	}
	return v
}

// doSlice performs the slice operation on a tensor, into prealloc if it fits
func doSlice(prealloc gorgonia.Value, input *tensor.Dense, starts, ends, axes, steps []int64) (*tensor.Dense, error) {
	input, err := denseValue(input)
	if err != nil {
		return nil, err
	}
	inputShape := input.Shape()
	numDims := len(inputShape)

	// Initialize params for all dimensions (default: full slice)
	params := make([]sliceParam, numDims)
	for i := range params {
		params[i] = sliceParam{0, int64(inputShape[i]), 1}
	}

	// Apply specified slices
	outputShape := make(tensor.Shape, numDims)
	copy(outputShape, inputShape)

	for i, axis := range axes {
		if axis < 0 {
			axis = int64(numDims) + axis
		}
		params[axis] = normalizeSliceParam(starts[i], ends[i], steps[i], int64(inputShape[axis]))
		outputShape[axis] = params[axis].size()
	}

	result := reuse(prealloc, outputShape, input.Dtype())

	if outputShape.TotalSize() == 0 {
		return result, nil
	}

	start, strides := 0, make([]int, numDims)
	for dim, stride := numDims-1, 1; dim >= 0; dim-- {
		start += int(params[dim].start) * stride
		strides[dim] = int(params[dim].step) * stride
		stride *= inputShape[dim]
	}
	if !copyStrided(result.Data(), input.Data(), outputShape, start, strides) {
		return nil, fmt.Errorf("slice: unsupported type %v", input.Dtype())
	}
	return result, nil
}

// copyStrided fills dst, which has the given shape, from src: the first element
// is at start, and a step along a dimension moves by its stride. It reports false
// for a type it does not know.
func copyStrided(dst, src interface{}, shape tensor.Shape, start int, strides []int) bool {
	switch dst := dst.(type) {
	case []float32:
		copyStridedOf(dst, src.([]float32), shape, start, strides)
	case []float64:
		copyStridedOf(dst, src.([]float64), shape, start, strides)
	case []int:
		copyStridedOf(dst, src.([]int), shape, start, strides)
	case []int8:
		copyStridedOf(dst, src.([]int8), shape, start, strides)
	case []int16:
		copyStridedOf(dst, src.([]int16), shape, start, strides)
	case []int32:
		copyStridedOf(dst, src.([]int32), shape, start, strides)
	case []int64:
		copyStridedOf(dst, src.([]int64), shape, start, strides)
	case []uint:
		copyStridedOf(dst, src.([]uint), shape, start, strides)
	case []uint8:
		copyStridedOf(dst, src.([]uint8), shape, start, strides)
	case []uint16:
		copyStridedOf(dst, src.([]uint16), shape, start, strides)
	case []uint32:
		copyStridedOf(dst, src.([]uint32), shape, start, strides)
	case []uint64:
		copyStridedOf(dst, src.([]uint64), shape, start, strides)
	case []bool:
		copyStridedOf(dst, src.([]bool), shape, start, strides)
	case []string:
		copyStridedOf(dst, src.([]string), shape, start, strides)
	case []complex64:
		copyStridedOf(dst, src.([]complex64), shape, start, strides)
	case []complex128:
		copyStridedOf(dst, src.([]complex128), shape, start, strides)
	default:
		return false
	}
	return true
}

func copyStridedOf[T any](dst, src []T, shape tensor.Shape, at int, strides []int) {
	// What is contiguous at the end is copied at once.
	run, dims := 1, len(shape)
	for ; dims > 0 && (shape[dims-1] == 1 || strides[dims-1] == run); dims-- {
		run *= shape[dims-1]
	}
	last, step := 1, 0
	if dims > 0 {
		dims--
		last, step = shape[dims], strides[dims]
	}
	coords := make([]int, dims)
	for len(dst) > 0 {
		if run == 1 {
			for i := range dst[:last] {
				dst[i] = src[at+i*step]
			}
		} else {
			for i := 0; i < last; i++ {
				copy(dst[i*run:(i+1)*run], src[at+i*step:])
			}
		}
		dst = dst[last*run:]
		for d := dims - 1; d >= 0; d-- {
			coords[d]++
			at += strides[d]
			if coords[d] < shape[d] {
				break
			}
			at -= shape[d] * strides[d]
			coords[d] = 0
		}
	}
}

// sliceOp slices a tensor. Gorgonia has one too, which copies element by element
// and takes two slices for the same if their bounds differ by multiples of 256.
type sliceOp struct {
	pureOp
	starts []int64
	ends   []int64
	axes   []int64
	steps  []int64
}

func (s *sliceOp) Arity() int { return 1 }

func (s *sliceOp) Type() hm.Type {
	a := hm.TypeVariable('a')
	return hm.NewFnType(a, a)
}

func (s *sliceOp) InferShape(inputs ...gorgonia.DimSizer) (tensor.Shape, error) {
	if inputs[0] == nil {
		return nil, fmt.Errorf("slice: infershape failed, nil shape")
	}
	inputShape := inputs[0].(tensor.Shape)
	outputShape := make(tensor.Shape, len(inputShape))
	copy(outputShape, inputShape)

	for i, axis := range s.axes {
		if axis < 0 {
			axis = int64(len(inputShape)) + axis
		}
		p := normalizeSliceParam(s.starts[i], s.ends[i], s.steps[i], int64(inputShape[axis]))
		outputShape[axis] = p.size()
	}

	return outputShape, nil
}

func (s *sliceOp) Do(inputs ...gorgonia.Value) (gorgonia.Value, error) {
	return s.UsePreallocDo(nil, inputs...)
}

// UsePreallocDo lets the VM reuse the memory of the previous run.
func (s *sliceOp) UsePreallocDo(prealloc gorgonia.Value, inputs ...gorgonia.Value) (gorgonia.Value, error) {
	input, err := denseValue(inputs[0])
	if err != nil {
		return nil, fmt.Errorf("slice: %w", err)
	}
	return doSlice(prealloc, input, s.starts, s.ends, s.axes, s.steps)
}

func (s *sliceOp) String() string {
	return fmt.Sprintf("Slice(starts %v, ends %v, axes %v, steps %v)", s.starts, s.ends, s.axes, s.steps)
}
func (s *sliceOp) WriteHash(h hash.Hash) { writeString(h, s) }
func (s *sliceOp) Hashcode() uint32      { return hashString(s) }

type slice struct{}

func newSlice() operator {
	return &slice{}
}

func (s *slice) apply(g *Graph, ns ...*Node) error {
	n := ns[0]
	// Slice has 3-5 inputs: data, starts, ends, [axes], [steps]. The optional
	// ones may be omitted, so key the children on their input ordinal rather
	// than on their position.
	childByWeight := getChildrenByInputIndex(g.g, n)

	// Get data (input 0)
	dataNode := childByWeight[0]
	if dataNode == nil || dataNode.gorgoniaNode == nil {
		return fmt.Errorf("slice: data input is missing")
	}
	data := dataNode.gorgoniaNode
	dataShape := data.Shape()
	numDims := len(dataShape)

	// Get slice parameters from inputs
	startsNode := childByWeight[1]
	endsNode := childByWeight[2]
	axesNode := childByWeight[3]
	stepsNode := childByWeight[4]

	// starts/ends/axes/steps are baked into the slice the graph performs — they
	// determine the output shape — so they have to be read at build time
	// whatever their provenance. See staticTensorFromNode.
	startsTensor := staticTensorFromNode(startsNode)
	endsTensor := staticTensorFromNode(endsNode)

	if startsTensor == nil {
		return fmt.Errorf("slice: starts input is missing or not a constant tensor")
	}
	if endsTensor == nil {
		return fmt.Errorf("slice: ends input is missing or not a constant tensor")
	}

	starts := tensorToInt64Slice(startsTensor)
	ends := tensorToInt64Slice(endsTensor)

	// A parameter read above may have come from a graph input, so anything
	// derived from it is not a compile-time constant. Track that, so the fold
	// below cannot claim provenance its inputs do not have. Omitted optional
	// inputs contribute nothing: their defaults are constants.
	paramsConst := isConstNode(startsNode) && isConstNode(endsNode)

	// Optional axes (defaults to 0, 1, 2, ...)
	var axes []int64
	if axesTensor := staticTensorFromNode(axesNode); axesTensor != nil {
		axes = tensorToInt64Slice(axesTensor)
		paramsConst = paramsConst && isConstNode(axesNode)
	} else {
		axesLen := len(starts)
		if axesLen > numDims {
			axesLen = numDims
			starts = starts[:axesLen]
			ends = ends[:axesLen]
		}
		axes = make([]int64, axesLen)
		for i := range axes {
			axes[i] = int64(i)
		}
	}

	// Optional steps (defaults to 1)
	var steps []int64
	if stepsTensor := staticTensorFromNode(stepsNode); stepsTensor != nil {
		steps = tensorToInt64Slice(stepsTensor)
		paramsConst = paramsConst && isConstNode(stepsNode)
	} else {
		steps = make([]int64, len(starts))
		for i := range steps {
			steps[i] = 1
		}
	}

	// Validate axes
	for _, axis := range axes {
		if axis < 0 {
			axis = int64(numDims) + axis
		}
		if axis < 0 || int(axis) >= numDims {
			return fmt.Errorf("slice: axis %d out of range for %d dimensions", axis, numDims)
		}
	}

	// If data is a genuine compile-time constant, perform the slice immediately.
	// Anything else goes down the symbolic path, which computes the same result
	// at run time from whatever is bound then.
	dataTensor := constTensorFromNode(dataNode)
	if dataTensor != nil {
		dataD, ok := dataTensor.(*tensor.Dense)
		if !ok {
			return fmt.Errorf("slice: data must be a dense tensor")
		}
		result, err := doSlice(nil, dataD, starts, ends, axes, steps)
		if err != nil {
			return fmt.Errorf("slice constant: %w", err)
		}
		// The data was a proven constant, but a slice parameter may not have
		// been: the result is only a constant when every input to it was.
		n.t = result
		n.constant = paramsConst
		n.gorgoniaNode = gorgonia.NodeFromAny(g.exprgraph, result, gorgonia.WithName(getUniqNodeName("slice_const")))
		return nil
	}

	var err error
	n.gorgoniaNode, err = gorgonia.ApplyOp(&sliceOp{starts: starts, ends: ends, axes: axes, steps: steps}, data)
	return err
}

func (s *slice) init(o onnx.Operation) error {
	return nil
}
