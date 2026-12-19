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

// https://github.com/onnx/onnx/blob/main/docs/Operators.md#Tile

func init() {
	register("Tile", newTile)
}

type tileOp struct {
	newResult
	repeats []int64
}

func (t *tileOp) Arity() int { return 1 }

func (t *tileOp) Type() hm.Type {
	a := hm.TypeVariable('a')
	return hm.NewFnType(a, a)
}

func (t *tileOp) InferShape(inputs ...gorgonia.DimSizer) (tensor.Shape, error) {
	if inputs[0] == nil {
		return nil, fmt.Errorf("tile: infershape failed, nil shape")
	}
	inputShape := inputs[0].(tensor.Shape)
	outputShape := make(tensor.Shape, len(inputShape))
	for i := range inputShape {
		if i < len(t.repeats) {
			outputShape[i] = inputShape[i] * int(t.repeats[i])
		} else {
			outputShape[i] = inputShape[i]
		}
	}
	return outputShape, nil
}

func (t *tileOp) Do(inputs ...gorgonia.Value) (gorgonia.Value, error) {
	return t.UsePreallocDo(nil, inputs...)
}

// UsePreallocDo lets the VM choose the memory of the result.
func (t *tileOp) UsePreallocDo(prealloc gorgonia.Value, inputs ...gorgonia.Value) (gorgonia.Value, error) {
	if len(inputs) != 1 {
		return nil, fmt.Errorf("tile: expected 1 input, got %d", len(inputs))
	}
	input, err := denseValue(inputs[0])
	if err != nil {
		return nil, fmt.Errorf("tile: %w", err)
	}
	shape, err := t.InferShape(input.Shape())
	if err != nil {
		return nil, err
	}
	result := reuse(prealloc, shape, input.Dtype())
	if shape.TotalSize() == 0 {
		return result, nil
	}

	// What does not repeat at the end moves together.
	in := input.Shape()
	block, dims := 1, len(in)
	for ; dims > 0 && shape[dims-1] == in[dims-1]; dims-- {
		block *= in[dims-1]
	}
	from := make([]int, 0, shape[:dims].TotalSize())
	at := make([]int, dims)
	for i := 0; i < cap(from); i++ {
		flatToCoordsInPlace(i, shape[:dims], at)
		run := 0
		for d, c := range at {
			run = run*in[d] + c%in[d]
		}
		from = append(from, run)
	}
	src, err := elements(input)
	if err != nil {
		return nil, fmt.Errorf("tile: %w", err)
	}
	dst, err := elements(result)
	if err != nil {
		return nil, fmt.Errorf("tile: %w", err)
	}
	if !copyRuns(dst, src, block, from) {
		return nil, fmt.Errorf("tile: unsupported type %v", input.Dtype())
	}
	return result, nil
}

func (t *tileOp) ReturnsPtr() bool     { return false }
func (t *tileOp) CallsExtern() bool    { return false }
func (t *tileOp) OverwritesInput() int { return -1 }

func (t *tileOp) WriteHash(h hash.Hash) {
	binary.Write(h, binary.LittleEndian, []byte("tile"))
	for _, r := range t.repeats {
		binary.Write(h, binary.LittleEndian, r)
	}
}

func (t *tileOp) Hashcode() uint32 {
	h := fnv.New32a()
	t.WriteHash(h)
	return h.Sum32()
}

func (t *tileOp) String() string { return "Tile" }

type tile struct{}

func newTile() operator {
	return &tile{}
}

func (t *tile) apply(g *Graph, ns ...*Node) error {
	n := ns[0]
	children := getOrderedChildren(g.g, n)
	err := checkCondition(children, 2)
	if err != nil {
		return err
	}

	input := children[0].gorgoniaNode
	repeatsNode := children[1]

	// repeats is baked into the op and determines the output shape, so it has to
	// be read at build time whatever its provenance
	repeatsTensor := staticTensorFromNode(repeatsNode)
	if repeatsTensor == nil {
		return fmt.Errorf("tile: repeats must be a constant tensor")
	}

	repeats := tensorToInt64Slice(repeatsTensor)

	op := &tileOp{repeats: repeats}
	n.gorgoniaNode, err = gorgonia.ApplyOp(op, input)
	return err
}

func (t *tile) init(o onnx.Operation) error {
	return nil
}
