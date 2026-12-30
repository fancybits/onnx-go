package gorgonnx

import (
	"encoding/binary"
	"fmt"
	"hash"
	"hash/fnv"

	"github.com/chewxy/hm"
	"github.com/owulveryck/onnx-go"
	"gorgonia.org/gorgonia"
	"gorgonia.org/tensor"
)

// https://github.com/onnx/onnx/blob/main/docs/Operators.md#ReverseSequence

func init() {
	register("ReverseSequence", newReverseSequence)
}

type reverseSequenceOp struct {
	newResult
	batchAxis int
	timeAxis  int
	seqLens   []int64
}

func (r *reverseSequenceOp) Arity() int { return 1 }

func (r *reverseSequenceOp) Type() hm.Type {
	a := hm.TypeVariable('a')
	return hm.NewFnType(a, a)
}

func (r *reverseSequenceOp) InferShape(inputs ...gorgonia.DimSizer) (tensor.Shape, error) {
	if inputs[0] == nil {
		return nil, fmt.Errorf("reverseSequence: infershape failed, nil shape")
	}
	return inputs[0].(tensor.Shape).Clone(), nil
}

func (r *reverseSequenceOp) Do(inputs ...gorgonia.Value) (gorgonia.Value, error) {
	return r.UsePreallocDo(nil, inputs...)
}

// UsePreallocDo lets the VM choose the memory of the result.
func (r *reverseSequenceOp) UsePreallocDo(prealloc gorgonia.Value, inputs ...gorgonia.Value) (gorgonia.Value, error) {
	if len(inputs) != 1 {
		return nil, fmt.Errorf("reverseSequence: expected 1 input, got %d", len(inputs))
	}
	input, err := denseValue(inputs[0])
	if err != nil {
		return nil, fmt.Errorf("reverseSequence: %w", err)
	}
	shape := input.Shape()
	first, last := r.batchAxis, r.timeAxis
	if first > last {
		first, last = last, first
	}
	if first < 0 || first == last || last >= len(shape) {
		return nil, fmt.Errorf("reverseSequence: batch axis %d and time axis %d do not fit shape %v", r.batchAxis, r.timeAxis, shape)
	}
	if len(r.seqLens) < shape[r.batchAxis] {
		return nil, fmt.Errorf("reverseSequence: %d sequence lengths for a batch of %d", len(r.seqLens), shape[r.batchAxis])
	}

	// What comes after both axes moves together.
	block := shape[last+1:].TotalSize()
	from := make([]int, 0, shape[:last+1].TotalSize())
	at := make([]int, last+1)
	for i := 0; i < cap(from); i++ {
		flatToCoordsInPlace(i, shape[:last+1], at)
		move := 0
		if t, n := at[r.timeAxis], int(r.seqLens[at[r.batchAxis]]); t < n {
			if n > shape[r.timeAxis] {
				n = shape[r.timeAxis]
			}
			move = n - 1 - 2*t // from t to n-1-t
		}
		if r.timeAxis == first {
			move *= shape[first+1 : last+1].TotalSize()
		}
		from = append(from, i+move)
	}
	result := reuse(prealloc, shape, input.Dtype())
	if shape.TotalSize() == 0 {
		return result, nil
	}
	if !copyRuns(result.Data(), input.Data(), block, from) {
		return nil, fmt.Errorf("reverseSequence: unsupported type %v", input.Dtype())
	}
	return result, nil
}

func (r *reverseSequenceOp) ReturnsPtr() bool     { return false }
func (r *reverseSequenceOp) CallsExtern() bool    { return false }
func (r *reverseSequenceOp) OverwritesInput() int { return -1 }

func (r *reverseSequenceOp) WriteHash(h hash.Hash) {
	binary.Write(h, binary.LittleEndian, []byte("reverseSequence"))
	binary.Write(h, binary.LittleEndian, int64(r.batchAxis))
	binary.Write(h, binary.LittleEndian, int64(r.timeAxis))
	binary.Write(h, binary.LittleEndian, r.seqLens)
}

func (r *reverseSequenceOp) Hashcode() uint32 {
	h := fnv.New32a()
	r.WriteHash(h)
	return h.Sum32()
}

func (r *reverseSequenceOp) String() string { return "ReverseSequence" }

type reverseSequence struct {
	batchAxis int
	timeAxis  int
}

func newReverseSequence() operator {
	return &reverseSequence{
		batchAxis: 1, // default
		timeAxis:  0, // default
	}
}

func (r *reverseSequence) apply(g *Graph, ns ...*Node) error {
	n := ns[0]
	children := getOrderedChildren(g.g, n)
	err := checkCondition(children, 2)
	if err != nil {
		return err
	}

	input := children[0].gorgoniaNode
	seqLensNode := children[1]

	// sequence_lens is baked into the op, so it has to be read at build time
	// whatever its provenance
	seqLensTensor := staticTensorFromNode(seqLensNode)
	if seqLensTensor == nil {
		return fmt.Errorf("reverseSequence: sequence_lens must be a constant tensor")
	}

	seqLens := tensorToInt64Slice(seqLensTensor)

	op := &reverseSequenceOp{
		batchAxis: r.batchAxis,
		timeAxis:  r.timeAxis,
		seqLens:   seqLens,
	}
	n.gorgoniaNode, err = gorgonia.ApplyOp(op, input)
	return err
}

func (r *reverseSequence) init(o onnx.Operation) error {
	if batchAxis, ok := o.Attributes["batch_axis"]; ok {
		if ba, ok := batchAxis.(int64); ok {
			r.batchAxis = int(ba)
		}
	}

	if timeAxis, ok := o.Attributes["time_axis"]; ok {
		if ta, ok := timeAxis.(int64); ok {
			r.timeAxis = int(ta)
		}
	}

	return nil
}
