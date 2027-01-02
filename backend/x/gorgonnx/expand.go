package gorgonnx

import (
	"fmt"
	"hash"

	"github.com/chewxy/hm"
	"github.com/owulveryck/onnx-go"
	"gorgonia.org/gorgonia"
	"gorgonia.org/tensor"
)

// https://github.com/onnx/onnx/blob/main/docs/Operators.md#Expand

func init() {
	register("Expand", newExpand)
}

type expand struct{}

func newExpand() operator {
	return &expand{}
}

func (e *expand) apply(g *Graph, ns ...*Node) error {
	n := ns[0]
	children := getOrderedChildren(g.g, n)
	if err := checkCondition(children, 2); err != nil {
		return err
	}

	inputNode := children[0]
	shapeNode := children[1]

	// Get target shape from the shape tensor. It determines the output shape,
	// so it has to be read at build time whatever its provenance.
	shapeTensor := staticTensorFromNode(shapeNode)
	if shapeTensor == nil {
		return fmt.Errorf("expand: shape must be a constant tensor")
	}
	shape, _, _, err := broadcastShapes(inputNode.gorgoniaNode.Shape(), tensorToIntSlice(shapeTensor))
	if err != nil {
		return fmt.Errorf("expand: %w", err)
	}

	// If input is a constant tensor, compute the expand directly
	if inputTensor := constTensorFromNode(inputNode); inputTensor != nil {
		result, err := (&expandOp{shape: shape}).Do(inputTensor)
		if err != nil {
			return err
		}
		// The input was a proven constant, but the shape may have come from a
		// graph input: the result is one only when both were.
		n.t = result.(tensor.Tensor)
		n.constant = isConstNode(shapeNode)
		n.gorgoniaNode = gorgonia.NodeFromAny(g.exprgraph, result, gorgonia.WithName(getUniqNodeName("expand_result")))
		return nil
	}

	n.gorgoniaNode, err = expandTo(inputNode.gorgoniaNode, shape)
	return err
}

func (e *expand) init(o onnx.Operation) error {
	return nil
}

// expandTo repeats x along its dimensions of size 1, and along new ones in front of
// them, to get a shape that it broadcasts to.
func expandTo(x *gorgonia.Node, shape tensor.Shape) (*gorgonia.Node, error) {
	if sameDims(x.Shape(), shape) {
		return x, nil
	}
	return gorgonia.ApplyOp(&expandOp{dims: x.Dims(), shape: shape}, x)
}

// expandOp broadcasts a tensor to a shape. Gorgonia's Broadcast only does that for
// numbers and up to 4 dimensions.
type expandOp struct {
	pureOp
	newResult
	dims  int // of the input
	shape tensor.Shape
}

func (e *expandOp) Arity() int { return 1 }

func (e *expandOp) Type() hm.Type {
	a := hm.TypeVariable('a')
	return hm.NewFnType(typeOf(e.dims, a), typeOf(len(e.shape), a))
}

func (e *expandOp) InferShape(...gorgonia.DimSizer) (tensor.Shape, error) {
	return e.shape.Clone(), nil
}

func (e *expandOp) Do(inputs ...gorgonia.Value) (gorgonia.Value, error) {
	return e.UsePreallocDo(nil, inputs...)
}

// UsePreallocDo lets the VM choose the memory of the result.
func (e *expandOp) UsePreallocDo(prealloc gorgonia.Value, inputs ...gorgonia.Value) (gorgonia.Value, error) {
	x, err := denseValue(inputs[0])
	if err != nil {
		return nil, fmt.Errorf("%v: %w", e, err)
	}
	shape, in, _, err := broadcastShapes(x.Shape(), e.shape)
	if err != nil || !sameDims(shape, e.shape) {
		return nil, fmt.Errorf("%v: unexpected input shape %v", e, x.Shape())
	}
	out := reuse(prealloc, shape, x.Dtype())
	if shape.TotalSize() == 0 {
		return out, nil
	}
	strides := make([]int, len(shape))
	for i, stride := len(shape)-1, 1; i >= 0; i-- {
		if in[i] != 1 { // otherwise it repeats
			strides[i] = stride
			stride *= in[i]
		}
	}
	src, err := elements(x)
	if err != nil {
		return nil, fmt.Errorf("%v: %w", e, err)
	}
	dst, err := elements(out)
	if err != nil {
		return nil, fmt.Errorf("%v: %w", e, err)
	}
	if !copyStrided(dst, src, shape, 0, strides) {
		return nil, fmt.Errorf("%v: unsupported type %v", e, x.Dtype())
	}
	return out, nil
}

func (e *expandOp) WriteHash(h hash.Hash) { writeString(h, e) }
func (e *expandOp) Hashcode() uint32      { return hashString(e) }
func (e *expandOp) String() string        { return fmt.Sprintf("Expand%v", e.shape) }
