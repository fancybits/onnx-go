package gorgonnx

import (
	"fmt"
	"math"
	"math/rand"
	"testing"

	"github.com/stretchr/testify/require"
	"gorgonia.org/gorgonia"
	"gorgonia.org/tensor"
)

// The operators that only move or convert elements are compared, bit for bit, with
// the code they replaced, which went element by element.

var copiedTypes = []tensor.Dtype{
	tensor.Float32, tensor.Float64, tensor.Int, tensor.Int8, tensor.Int16, tensor.Int32, tensor.Int64,
	tensor.Uint8, tensor.Uint16, tensor.Uint32, tensor.Uint64, tensor.Bool, tensor.String,
}

var oddFloats = []float64{0, math.Copysign(0, -1), math.Inf(1), math.Inf(-1), math.NaN(), 0.5, -0.5, 1e10, -1e10, 1e30, 3e9, 255.9, -128.5}

// randomDense returns a tensor of any values: floats include infinities, NaNs
// and -0, integers their whole range.
func randomDense(r *rand.Rand, dt tensor.Dtype, shape ...int) *tensor.Dense {
	t := newDense(shape, dt)
	for i := 0; i < tensor.Shape(shape).TotalSize(); i++ {
		bits := r.Uint64() >> uint(r.Intn(64))
		f := r.NormFloat64() * 100
		switch r.Intn(4) {
		case 0:
			f = oddFloats[r.Intn(len(oddFloats))]
		case 1:
			f = math.Float64frombits(r.Uint64())
		}
		var v interface{}
		switch dt {
		case tensor.Float32:
			v = float32(f)
			if r.Intn(4) == 0 {
				v = math.Float32frombits(r.Uint32())
			}
		case tensor.Float64:
			v = f
		case tensor.Int:
			v = int(bits)
		case tensor.Int8:
			v = int8(bits)
		case tensor.Int16:
			v = int16(bits)
		case tensor.Int32:
			v = int32(bits)
		case tensor.Int64:
			v = int64(bits)
		case tensor.Uint8:
			v = uint8(bits)
		case tensor.Uint16:
			v = uint16(bits)
		case tensor.Uint32:
			v = uint32(bits)
		case tensor.Uint64:
			v = bits
		case tensor.Bool:
			v = bits&1 == 1
		case tensor.String:
			v = fmt.Sprint(bits)
		}
		t.Set(i, v)
	}
	return t
}

// sameBits tells -0 from 0 and one NaN from another, which an ordinary comparison
// does not.
func sameBits(t *testing.T, want, got gorgonia.Value, what string, args ...interface{}) {
	t.Helper()
	w, g := want.(*tensor.Dense), got.(*tensor.Dense)
	what = fmt.Sprintf(what, args...)
	require.Equal(t, w.Dtype(), g.Dtype(), what)
	require.True(t, sameDims(w.Shape(), g.Shape()), "%s: shape %v, want %v", what, g.Shape(), w.Shape())
	bits := func(v interface{}) interface{} {
		switch v := v.(type) {
		case float32:
			return math.Float32bits(v)
		case float64:
			return math.Float64bits(v)
		}
		return v
	}
	for i := 0; i < w.Shape().TotalSize(); i++ {
		if bits(w.Get(i)) != bits(g.Get(i)) {
			require.Fail(t, what, "element %d of %v is %v, want %v", i, w.Shape(), g.Get(i), w.Get(i))
		}
	}
}

// checkOp compares op with want on x, also when it gets memory for its result that
// holds something else, and that it leaves its inputs alone.
func checkOp(t *testing.T, op gorgonia.Op, want *tensor.Dense, inputs ...*tensor.Dense) {
	t.Helper()
	values, before := make([]gorgonia.Value, len(inputs)), make([]*tensor.Dense, len(inputs))
	for i, x := range inputs {
		values[i], before[i] = x, x.Clone().(*tensor.Dense)
	}
	got, err := op.Do(values...)
	require.NoError(t, err, "%v of %v %v", op, inputs[0].Dtype(), inputs[0].Shape())
	sameBits(t, want, got, "%+v of %v %v", op, inputs[0].Dtype(), inputs[0].Shape())
	if op, ok := op.(gorgonia.NewResultDoer); ok {
		used := randomDense(rand.New(rand.NewSource(2)), want.Dtype(), want.Shape()...)
		got, err := op.UsePreallocDo(used, values...)
		require.NoError(t, err)
		if want.Dims() > 0 {
			require.Same(t, used, got, "%v did not use the memory it got", op)
		}
		sameBits(t, want, got, "%+v of %v %v, in used memory", op, inputs[0].Dtype(), inputs[0].Shape())
	}
	for i := range inputs {
		sameBits(t, before[i], inputs[i], "input %d of %v", i, op)
	}
}

func randomShape(r *rand.Rand, rank int) []int {
	shape := make([]int, rank)
	for i := range shape {
		shape[i] = 1 + r.Intn(7)
	}
	return shape
}

func TestGatherAsBefore(t *testing.T) {
	r := rand.New(rand.NewSource(1))
	for i := 0; i < 4000; i++ {
		dt := copiedTypes[i%len(copiedTypes)]
		x := randomDense(r, dt, randomShape(r, 1+r.Intn(4))...)
		axis := r.Intn(x.Dims())
		size := x.Shape()[axis]
		indices := randomDense(r, tensor.Int64, randomShape(r, r.Intn(4))...)
		for j := 0; j < indices.Shape().TotalSize(); j++ {
			indices.Set(j, int64(r.Intn(2*size)-size)) // negative ones count from the end
		}
		want := tensor.New(tensor.WithShape(gatherOutputShape(x.Shape(), indices.Shape(), axis)...), tensor.Of(dt))
		oldGather(x, want, tensorToInt64Slice(indices), indices.Shape(), axis)
		if r.Intn(2) == 0 {
			axis -= x.Dims()
		}
		checkOp(t, &gatherOp{axis: axis}, want, x, indices)
		checkOp(t, &gatherOp{axis: axis, indices: tensorToInt64Slice(indices), indicesShape: indices.Shape()}, want, x)
	}
}

func TestGatherChecksIndices(t *testing.T) {
	x := tensor.New(tensor.WithShape(2, 3), tensor.WithBacking([]float32{1, 2, 3, 4, 5, 6}))
	for _, tc := range []struct {
		axis  int
		index int64
	}{{0, 2}, {0, -3}, {1, 3}, {1, -4}, {1, math.MaxInt64}, {2, 0}} {
		_, err := doGather(nil, x, []int64{tc.index}, tensor.Shape{1}, tc.axis)
		require.Error(t, err, "%+v", tc)
	}
}

// oldGather computes the coordinates of every element.
func oldGather(data, result *tensor.Dense, indices []int64, indicesShape tensor.Shape, axis int) {
	srcShape := data.Shape()
	dstShape := result.Shape()
	srcStrides := data.Strides()
	dstStrides := result.Strides()
	numIndicesDims := len(indicesShape)

	dstCoords := make([]int, len(dstShape))
	srcCoords := make([]int, len(srcShape))

	for dstIdx := 0; dstIdx < dstShape.TotalSize(); dstIdx++ {
		flatToCoordsInPlace(dstIdx, dstShape, dstCoords)
		copy(srcCoords[:axis], dstCoords[:axis])

		idxFlat := coordsToFlat(dstCoords[axis:axis+numIndicesDims], indicesShape)
		srcIdx := int(indices[idxFlat])
		if srcIdx < 0 {
			srcIdx = srcShape[axis] + srcIdx
		}
		srcCoords[axis] = srcIdx
		copy(srcCoords[axis+1:], dstCoords[axis+numIndicesDims:])

		result.Set(coordsToFlatWithStrides(dstCoords, dstStrides), data.Get(coordsToFlatWithStrides(srcCoords, srcStrides)))
	}
}

// coordsToFlat converts multi-dimensional coordinates to a flat index
func coordsToFlat(coords []int, shape tensor.Shape) int {
	idx := 0
	stride := 1
	for i := len(shape) - 1; i >= 0; i-- {
		idx += coords[i] * stride
		stride *= shape[i]
	}
	return idx
}

// coordsToFlatWithStrides converts multi-dimensional coordinates to a flat index using precomputed strides
func coordsToFlatWithStrides(coords []int, strides []int) int {
	idx := 0
	for i, c := range coords {
		idx += c * strides[i]
	}
	return idx
}

func TestTransposeAsBefore(t *testing.T) {
	r := rand.New(rand.NewSource(1))
	for i := 0; i < 4000; i++ {
		x := randomDense(r, copiedTypes[i%len(copiedTypes)], randomShape(r, 2+r.Intn(4))...)
		perm := r.Perm(x.Dims())
		// Gorgonia's does nothing for this one; transposeNode never asks for it.
		if ordered, _ := tensor.IsMonotonicInts(perm); ordered {
			continue
		}
		want, err := tensor.Transpose(x, append([]int(nil), perm...)...)
		require.NoError(t, err)
		checkOp(t, &transposeOp{perm: perm}, want.(*tensor.Dense), x)
	}
}

func TestReverseSequenceAsBefore(t *testing.T) {
	r := rand.New(rand.NewSource(1))
	for i := 0; i < 4000; i++ {
		x := randomDense(r, copiedTypes[i%len(copiedTypes)], randomShape(r, 2+r.Intn(3))...)
		axes := r.Perm(x.Dims())
		op := &reverseSequenceOp{batchAxis: axes[0], timeAxis: axes[1]}
		for b := 0; b < x.Shape()[axes[0]]; b++ {
			op.seqLens = append(op.seqLens, int64(r.Intn(10)-1)) // also more than there are
		}
		checkOp(t, op, oldReverseSequence(op, x), x)
	}
}

func TestReverseSequenceChecksItsParameters(t *testing.T) {
	x := tensor.New(tensor.WithShape(2, 2), tensor.Of(tensor.Float32))
	for _, op := range []*reverseSequenceOp{
		{batchAxis: 1, timeAxis: 1, seqLens: []int64{1, 1}},
		{batchAxis: 2, timeAxis: 0, seqLens: []int64{1, 1}},
		{batchAxis: 0, timeAxis: -1, seqLens: []int64{1, 1}},
		{batchAxis: 0, timeAxis: 1, seqLens: []int64{1}},
	} {
		_, err := op.Do(x)
		require.Error(t, err, "%+v", op)
	}
}

// oldReverseSequence swaps one element at a time.
func oldReverseSequence(r *reverseSequenceOp, input *tensor.Dense) *tensor.Dense {
	inputShape := input.Shape()
	result := input.Clone().(*tensor.Dense)

	// For each batch, reverse the first seqLen elements along the time axis
	batchSize := inputShape[r.batchAxis]
	timeSize := inputShape[r.timeAxis]

	for b := 0; b < batchSize; b++ {
		seqLen := int(r.seqLens[b])
		if seqLen > timeSize {
			seqLen = timeSize
		}

		// Reverse the elements from 0 to seqLen-1 along the time axis for this batch
		for t := 0; t < seqLen/2; t++ {
			reverseT := seqLen - 1 - t

			// Get indices for the two positions to swap
			idx1 := make([]int, len(inputShape))
			idx2 := make([]int, len(inputShape))

			idx1[r.batchAxis] = b
			idx1[r.timeAxis] = t
			idx2[r.batchAxis] = b
			idx2[r.timeAxis] = reverseT

			// For other dimensions, iterate over all possible values
			err := reverseSequenceSwap(result, inputShape, idx1, idx2, 0, r.batchAxis, r.timeAxis)
			if err != nil {
				panic(err)
			}
		}
	}

	return result
}

// reverseSequenceSwap recursively swaps elements along non-batch/time dimensions

func reverseSequenceSwap(t *tensor.Dense, shape tensor.Shape, idx1, idx2 []int, dim, batchAxis, timeAxis int) error {
	if dim >= len(shape) {
		// Base case: perform the swap
		val1, err := t.At(idx1...)
		if err != nil {
			return err
		}
		val2, err := t.At(idx2...)
		if err != nil {
			return err
		}
		if err := t.SetAt(val2, idx1...); err != nil {
			return err
		}
		if err := t.SetAt(val1, idx2...); err != nil {
			return err
		}
		return nil
	}

	// Skip batch and time axes (already handled in outer loop)
	if dim == batchAxis || dim == timeAxis {
		return reverseSequenceSwap(t, shape, idx1, idx2, dim+1, batchAxis, timeAxis)
	}

	// Iterate over this dimension
	for i := 0; i < shape[dim]; i++ {
		idx1[dim] = i
		idx2[dim] = i
		if err := reverseSequenceSwap(t, shape, idx1, idx2, dim+1, batchAxis, timeAxis); err != nil {
			return err
		}
	}
	return nil
}

func TestCastAsBefore(t *testing.T) {
	r := rand.New(rand.NewSource(1))
	types := copiedTypes[:len(copiedTypes)-1] // all but strings
	for _, from := range types {
		for _, to := range types {
			for _, shape := range [][]int{{}, {1}, {3, 5}, {255}, {256}, {2, 257}, {3, 400}} {
				x := randomDense(r, from, shape...)
				want := x.Clone().(*tensor.Dense)
				if from != to {
					want = tensor.New(tensor.WithShape(shape...), tensor.Of(to))
					for i := 0; i < x.Shape().TotalSize(); i++ {
						want.Set(i, oldConvert(x.Get(i), to))
					}
				}
				checkOp(t, &castOp{to: to}, want, x)
			}
		}
	}
	_, err := (&castOp{to: tensor.Float32}).Do(randomDense(r, tensor.String, 2))
	require.Error(t, err)
}

func oldConvert(val interface{}, to tensor.Dtype) interface{} {
	// Convert to float64 as intermediate
	var f float64
	switch v := val.(type) {
	case float32:
		f = float64(v)
	case float64:
		f = v
	case int:
		f = float64(v)
	case int8:
		f = float64(v)
	case int16:
		f = float64(v)
	case int32:
		f = float64(v)
	case int64:
		f = float64(v)
	case uint8:
		f = float64(v)
	case uint16:
		f = float64(v)
	case uint32:
		f = float64(v)
	case uint64:
		f = float64(v)
	case bool:
		if v {
			f = 1
		} else {
			f = 0
		}
	default:
		return val // Can't convert, return as-is
	}

	// Convert to target type
	switch to {
	case tensor.Float32:
		return float32(f)
	case tensor.Float64:
		return f
	case tensor.Int:
		return int(f)
	case tensor.Int8:
		return int8(f)
	case tensor.Int16:
		return int16(f)
	case tensor.Int32:
		return int32(f)
	case tensor.Int64:
		return int64(f)
	case tensor.Uint8:
		return uint8(f)
	case tensor.Uint16:
		return uint16(f)
	case tensor.Uint32:
		return uint32(f)
	case tensor.Uint64:
		return uint64(f)
	case tensor.Bool:
		return f != 0
	default:
		return val
	}
}

func TestTileAsBefore(t *testing.T) {
	r := rand.New(rand.NewSource(1))
	for i := 0; i < 2000; i++ {
		dt := copiedTypes[i%len(copiedTypes)]
		x := randomDense(r, dt, randomShape(r, 1+r.Intn(4))...)
		repeats := make([]int64, r.Intn(x.Dims()+1)) // those left out are 1
		for j := range repeats {
			repeats[j] = int64(1 + r.Intn(3))
		}
		op := &tileOp{repeats: repeats}
		shape, err := op.InferShape(x.Shape())
		require.NoError(t, err)
		want := tensor.New(tensor.WithShape(shape...), tensor.Of(dt))
		for j := 0; j < shape.TotalSize(); j++ {
			at := flatToCoords(j, shape)
			for d := range at {
				at[d] %= x.Shape()[d]
			}
			want.Set(j, x.Get(coordsToFlatWithStrides(at, x.Strides())))
		}
		checkOp(t, op, want, x)
	}
}

func TestConcatAsBefore(t *testing.T) {
	r := rand.New(rand.NewSource(1))
	for i := 0; i < 4000; i++ {
		dt := copiedTypes[i%len(copiedTypes)]
		shape := randomShape(r, 1+r.Intn(4))
		axis := r.Intn(len(shape))
		inputs := make([]*tensor.Dense, 2+r.Intn(4))
		others := make([]tensor.Tensor, len(inputs))
		for j := range inputs {
			shape[axis] = 1 + r.Intn(5)
			inputs[j] = randomDense(r, dt, shape...)
			others[j] = inputs[j]
		}
		want, err := tensor.Concat(axis, others[0], others[1:]...)
		require.NoError(t, err)
		checkOp(t, &concatOp{axis: axis, inputs: len(inputs)}, want.(*tensor.Dense), inputs...)
	}
}

func TestConcatChecksItsInputs(t *testing.T) {
	dense := func(dt tensor.Dtype, shape ...int) *tensor.Dense {
		return tensor.New(tensor.WithShape(shape...), tensor.Of(dt))
	}
	for _, tc := range []struct {
		axis int
		a, b *tensor.Dense
	}{
		{0, dense(tensor.Float32, 2, 3), dense(tensor.Float32, 2, 4)},
		{1, dense(tensor.Float32, 2, 3), dense(tensor.Float32, 3, 3)},
		{2, dense(tensor.Float32, 2, 3), dense(tensor.Float32, 2, 3)},
		{-1, dense(tensor.Float32, 2, 3), dense(tensor.Float32, 2, 3)},
		{0, dense(tensor.Float32, 2, 3), dense(tensor.Float32, 6)},
		{0, dense(tensor.Float32, 2, 3), dense(tensor.Float64, 2, 3)},
	} {
		_, err := (&concatOp{axis: tc.axis, inputs: 2}).Do(tc.a, tc.b)
		require.Error(t, err, "%v of %v %v and %v %v", tc.axis, tc.a.Dtype(), tc.a.Shape(), tc.b.Dtype(), tc.b.Shape())
	}
}

func TestGlobalMaxAsBefore(t *testing.T) {
	r := rand.New(rand.NewSource(1))
	for i := 0; i < 2000; i++ {
		dt := []tensor.Dtype{tensor.Float32, tensor.Float64}[i%2]
		shape := randomShape(r, 3+r.Intn(3))
		shape[len(shape)-1] += r.Intn(30)
		// Without NaN, which used to be skipped unless it came last.
		x := tensor.New(tensor.WithShape(shape...), tensor.WithBacking(tensor.Random(dt, tensor.Shape(shape).TotalSize())))
		var max tensor.Tensor = x
		for d := len(shape) - 1; d > 1; d-- {
			var err error
			max, err = max.(*tensor.Dense).Max(d)
			require.NoError(t, err)
			shape[d] = 1
		}
		require.NoError(t, max.Reshape(shape...))
		n := threads(1 + r.Intn(3))
		checkOp(t, &globalMaxOp{threads: &n}, max.(*tensor.Dense), x)
	}
}
