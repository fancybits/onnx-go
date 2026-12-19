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

// https://github.com/onnx/onnx/blob/main/docs/Operators.md#Cast

func init() {
	register("Cast", newCast)
}

// castOp is a custom Gorgonia Op that converts tensor types
type castOp struct {
	newResult
	to tensor.Dtype
}

func (c *castOp) Arity() int { return 1 }

func (c *castOp) Type() hm.Type {
	// Use same type variable for input/output to satisfy Gorgonia's type inference
	// The actual type conversion happens at runtime in Do()
	a := hm.TypeVariable('a')
	return hm.NewFnType(a, a)
}

func (c *castOp) InferShape(inputs ...gorgonia.DimSizer) (tensor.Shape, error) {
	if inputs[0] == nil {
		return nil, fmt.Errorf("cast: nil input shape")
	}
	s, ok := inputs[0].(tensor.Shape)
	if !ok {
		return nil, fmt.Errorf("cast: expected tensor.Shape, got %T", inputs[0])
	}
	return s.Clone(), nil
}

func (c *castOp) Do(inputs ...gorgonia.Value) (gorgonia.Value, error) {
	return c.UsePreallocDo(nil, inputs...)
}

// UsePreallocDo lets the VM choose the memory of the result.
func (c *castOp) UsePreallocDo(prealloc gorgonia.Value, inputs ...gorgonia.Value) (gorgonia.Value, error) {
	if len(inputs) != 1 {
		return nil, fmt.Errorf("cast: expected 1 input, got %d", len(inputs))
	}
	input, err := denseValue(inputs[0])
	if err != nil {
		return nil, fmt.Errorf("cast: %w", err)
	}
	result := reuse(prealloc, input.Shape(), c.to)
	src, err := elements(input)
	if err != nil {
		return nil, fmt.Errorf("cast: %w", err)
	}
	dst, err := elements(result)
	if err != nil {
		return nil, fmt.Errorf("cast: %w", err)
	}
	if n := input.Shape().TotalSize(); input.Dtype() == c.to && copyBlocks(dst, src, 0, n, n, 1) {
		return result, nil
	}
	if !convert(dst, src, input.Shape().TotalSize()) {
		return nil, fmt.Errorf("cast: cannot convert %v to %v", input.Dtype(), c.to)
	}
	return result, nil
}

// convert sets the n elements of dst to those of src, converted to its type. It
// reports false for a type it does not know.
//
// All go through float64, some at a time, so that it takes one loop for every type
// instead of one for every pair.
func convert(dst, src interface{}, n int) bool {
	var buf [256]float64
	for at := 0; at < n; at += len(buf) {
		part := buf[:]
		if n-at < len(part) {
			part = part[:n-at]
		}
		if !toFloat64s(part, src, at) || !fromFloat64s(dst, at, part) {
			return false
		}
	}
	return true
}

// toFloat64s sets dst to the elements of src from at on.
func toFloat64s(dst []float64, src interface{}, at int) bool {
	switch src := src.(type) {
	case []float32:
		convertTo(dst, src[at:])
	case []float64:
		convertTo(dst, src[at:])
	case []int:
		convertTo(dst, src[at:])
	case []int8:
		convertTo(dst, src[at:])
	case []int16:
		convertTo(dst, src[at:])
	case []int32:
		convertTo(dst, src[at:])
	case []int64:
		convertTo(dst, src[at:])
	case []uint8:
		convertTo(dst, src[at:])
	case []uint16:
		convertTo(dst, src[at:])
	case []uint32:
		convertTo(dst, src[at:])
	case []uint64:
		convertTo(dst, src[at:])
	case []bool:
		for i, v := range src[at:][:len(dst)] {
			dst[i] = 0
			if v {
				dst[i] = 1
			}
		}
	default:
		return false
	}
	return true
}

// fromFloat64s sets the elements of dst from at on to src.
func fromFloat64s(dst interface{}, at int, src []float64) bool {
	switch dst := dst.(type) {
	case []float32:
		convertTo(dst[at:][:len(src)], src)
	case []float64:
		convertTo(dst[at:][:len(src)], src)
	case []int:
		convertTo(dst[at:][:len(src)], src)
	case []int8:
		convertTo(dst[at:][:len(src)], src)
	case []int16:
		convertTo(dst[at:][:len(src)], src)
	case []int32:
		convertTo(dst[at:][:len(src)], src)
	case []int64:
		convertTo(dst[at:][:len(src)], src)
	case []uint8:
		convertTo(dst[at:][:len(src)], src)
	case []uint16:
		convertTo(dst[at:][:len(src)], src)
	case []uint32:
		convertTo(dst[at:][:len(src)], src)
	case []uint64:
		convertTo(dst[at:][:len(src)], src)
	case []bool:
		dst = dst[at:]
		for i, v := range src {
			dst[i] = v != 0
		}
	default:
		return false
	}
	return true
}

type number interface {
	float32 | float64 | int | int8 | int16 | int32 | int64 | uint8 | uint16 | uint32 | uint64
}

func convertTo[D, S number](dst []D, src []S) {
	src = src[:len(dst)]
	for i := range dst {
		dst[i] = D(src[i])
	}
}

func (c *castOp) ReturnsPtr() bool     { return false }
func (c *castOp) CallsExtern() bool    { return false }
func (c *castOp) OverwritesInput() int { return -1 }

func (c *castOp) WriteHash(h hash.Hash) {
	binary.Write(h, binary.LittleEndian, []byte("cast"))
	binary.Write(h, binary.LittleEndian, []byte(c.to.String()))
}

func (c *castOp) Hashcode() uint32 {
	h := fnv.New32a()
	c.WriteHash(h)
	return h.Sum32()
}

func (c *castOp) String() string { return fmt.Sprintf("Cast[%v]", c.to) }

type cast struct {
	to tensor.Dtype
}

func newCast() operator {
	return &cast{}
}

func (c *cast) apply(g *Graph, ns ...*Node) error {
	n := ns[0]
	children := getOrderedChildren(g.g, n)
	err := checkCondition(children, 1)
	if err != nil {
		return err
	}

	input := children[0].gorgoniaNode

	// If the input type already matches, pass through. Like Identity, this
	// aliases the input exactly, so it carries the input's value and provenance
	// with it — dropping them would sever a constant chain that merely happens
	// to cast a value to the type it already has.
	if input.Dtype() == c.to {
		n.gorgoniaNode = input
		n.t = children[0].t
		n.constant = children[0].constant
		return nil
	}

	// If the input is a genuine compile-time constant, perform the cast
	// immediately and create a new constant. This is important for shape
	// computations that need values at graph construction time. A graph input
	// also has a value bound to it, but casting that would bake one run's data
	// into the graph, so it goes down the symbolic path below instead.
	if inputT := constTensorFromNode(children[0]); inputT != nil {
		op := &castOp{to: c.to}
		result, err := op.Do(inputT)
		if err != nil {
			return fmt.Errorf("cast constant: %w", err)
		}
		if t, ok := result.(tensor.Tensor); ok {
			n.t = t
			n.constant = true
		}
		n.gorgoniaNode = gorgonia.NodeFromAny(g.exprgraph, result, gorgonia.WithName(getUniqNodeName("cast_const")))
		return nil
	}

	// Create a tensor type with the target dtype
	tt := gorgonia.TensorType{Dims: input.Dims(), Of: c.to}

	// Create the cast operation node with explicit type and shape
	op := &castOp{to: c.to}
	n.gorgoniaNode = gorgonia.NewUniqueNode(
		gorgonia.WithType(tt),
		gorgonia.WithOp(op),
		gorgonia.WithChildren(gorgonia.Nodes{input}),
		gorgonia.In(g.exprgraph),
		gorgonia.WithShape(input.Shape()...),
	)
	return nil
}

func (c *cast) init(o onnx.Operation) error {
	to, ok := o.Attributes["to"]
	if !ok {
		return fmt.Errorf("cast: required attribute 'to' not found")
	}

	toInt, ok := to.(int64)
	if !ok {
		return fmt.Errorf("cast: 'to' attribute is not an int64")
	}

	// Map ONNX TensorProto_DataType to tensor.Dtype
	switch toInt {
	case 1: // FLOAT
		c.to = tensor.Float32
	case 2: // UINT8
		c.to = tensor.Uint8
	case 3: // INT8
		c.to = tensor.Int8
	case 4: // UINT16
		c.to = tensor.Uint16
	case 5: // INT16
		c.to = tensor.Int16
	case 6: // INT32
		c.to = tensor.Int32
	case 7: // INT64
		c.to = tensor.Int64
	case 9: // BOOL
		c.to = tensor.Bool
	case 11: // DOUBLE
		c.to = tensor.Float64
	case 12: // UINT32
		c.to = tensor.Uint32
	case 13: // UINT64
		c.to = tensor.Uint64
	default:
		return fmt.Errorf("cast: unsupported target type %d", toInt)
	}

	return nil
}
