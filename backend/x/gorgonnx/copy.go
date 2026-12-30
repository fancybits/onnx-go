package gorgonnx

import (
	"fmt"
	"reflect"

	"gorgonia.org/tensor"
)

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

// copyRuns fills dst with runs of n elements of src: run i is the one that starts
// at from[i]*n. It reports false for a type it does not know.
func copyRuns(dst, src interface{}, n int, from []int) bool {
	switch dst := dst.(type) {
	case []float32:
		copyRunsOf(dst, src.([]float32), n, from)
	case []float64:
		copyRunsOf(dst, src.([]float64), n, from)
	case []int:
		copyRunsOf(dst, src.([]int), n, from)
	case []int8:
		copyRunsOf(dst, src.([]int8), n, from)
	case []int16:
		copyRunsOf(dst, src.([]int16), n, from)
	case []int32:
		copyRunsOf(dst, src.([]int32), n, from)
	case []int64:
		copyRunsOf(dst, src.([]int64), n, from)
	case []uint:
		copyRunsOf(dst, src.([]uint), n, from)
	case []uint8:
		copyRunsOf(dst, src.([]uint8), n, from)
	case []uint16:
		copyRunsOf(dst, src.([]uint16), n, from)
	case []uint32:
		copyRunsOf(dst, src.([]uint32), n, from)
	case []uint64:
		copyRunsOf(dst, src.([]uint64), n, from)
	case []bool:
		copyRunsOf(dst, src.([]bool), n, from)
	case []string:
		copyRunsOf(dst, src.([]string), n, from)
	case []complex64:
		copyRunsOf(dst, src.([]complex64), n, from)
	case []complex128:
		copyRunsOf(dst, src.([]complex128), n, from)
	default:
		return false
	}
	return true
}

func copyRunsOf[T any](dst, src []T, n int, from []int) {
	if n == 1 {
		dst = dst[:len(from)]
		for i, at := range from {
			dst[i] = src[at]
		}
		return
	}
	for i, at := range from {
		copy(dst[i*n:(i+1)*n], src[at*n:(at+1)*n])
	}
}

// copyBlocks copies src, which is count blocks of n elements, to dst: the first
// block goes to at, and each other one row elements after the one before. It reports
// false for a type it does not know.
func copyBlocks(dst, src interface{}, at, row, n, count int) bool {
	switch dst := dst.(type) {
	case []float32:
		copyBlocksOf(dst, src.([]float32), at, row, n, count)
	case []float64:
		copyBlocksOf(dst, src.([]float64), at, row, n, count)
	case []int:
		copyBlocksOf(dst, src.([]int), at, row, n, count)
	case []int8:
		copyBlocksOf(dst, src.([]int8), at, row, n, count)
	case []int16:
		copyBlocksOf(dst, src.([]int16), at, row, n, count)
	case []int32:
		copyBlocksOf(dst, src.([]int32), at, row, n, count)
	case []int64:
		copyBlocksOf(dst, src.([]int64), at, row, n, count)
	case []uint:
		copyBlocksOf(dst, src.([]uint), at, row, n, count)
	case []uint8:
		copyBlocksOf(dst, src.([]uint8), at, row, n, count)
	case []uint16:
		copyBlocksOf(dst, src.([]uint16), at, row, n, count)
	case []uint32:
		copyBlocksOf(dst, src.([]uint32), at, row, n, count)
	case []uint64:
		copyBlocksOf(dst, src.([]uint64), at, row, n, count)
	case []bool:
		copyBlocksOf(dst, src.([]bool), at, row, n, count)
	case []string:
		copyBlocksOf(dst, src.([]string), at, row, n, count)
	case []complex64:
		copyBlocksOf(dst, src.([]complex64), at, row, n, count)
	case []complex128:
		copyBlocksOf(dst, src.([]complex128), at, row, n, count)
	default:
		return false
	}
	return true
}

func copyBlocksOf[T any](dst, src []T, at, row, n, count int) {
	for i := 0; i < count; i++ {
		copy(dst[at+i*row:][:n], src[i*n:])
	}
}

// elements returns the elements of t, which must be contiguous, as a slice. Data
// returns that of a scalar as a number instead, and panics if there are none.
func elements(t *tensor.Dense) (interface{}, error) {
	if t.Shape().TotalSize() == 0 {
		return reflect.MakeSlice(reflect.SliceOf(t.Dtype().Type), 0, 0).Interface(), nil
	}
	if t.IsScalar() {
		t = t.ShallowClone()
		if err := t.Reshape(1); err != nil {
			return nil, err
		}
	}
	return t.Data(), nil
}

// rowMajor returns a copy of t whose elements are in the order of its shape. Unlike
// Clone and Materialize it does not hide strings from the garbage collector (see
// newDense).
func rowMajor(t *tensor.Dense) (*tensor.Dense, error) {
	result := newDense(t.Shape(), t.Dtype())
	dst, err := elements(result)
	if err != nil {
		return nil, err
	}
	if t.IsScalar() {
		reflect.ValueOf(dst).Index(0).Set(reflect.ValueOf(t.Data()))
		return result, nil
	}
	src, err := elements(t)
	if err != nil {
		return nil, err
	}
	strides := t.Strides()
	if isRowMajor(t) {
		strides = result.Strides()
	}
	if len(strides) != t.Dims() {
		return nil, fmt.Errorf("unexpected strides %v of shape %v", strides, t.Shape())
	}
	if !copyStrided(dst, src, t.Shape(), 0, strides) {
		return nil, fmt.Errorf("unsupported type %v", t.Dtype())
	}
	return result, nil
}

// isRowMajor reports that t consists of its elements in the order of its shape and
// nothing else. Slices of transposed slices can have more than their shape says.
func isRowMajor(t *tensor.Dense) bool {
	shape, strides := t.Shape(), t.Strides()
	size := shape.TotalSize()
	if t.RequiresIterator() || t.MemSize() != uintptr(size)*t.Dtype().Size() {
		return false
	}
	long := 0
	for _, n := range shape {
		if n > 1 {
			long++
		}
	}
	if size == 0 || long < 2 { // there is only one order, whatever the strides are
		return true
	}
	if len(strides) != len(shape) {
		return false
	}
	step := 1
	for i := len(shape) - 1; i >= 0; i-- {
		if shape[i] != 1 && strides[i] != step {
			return false
		}
		step *= shape[i]
	}
	return true
}
