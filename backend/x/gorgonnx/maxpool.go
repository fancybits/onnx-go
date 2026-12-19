package gorgonnx

import (
	"errors"
	"fmt"
	"hash"
	"math"

	"github.com/chewxy/hm"
	"github.com/owulveryck/onnx-go"
	"gorgonia.org/gorgonia"
	"gorgonia.org/tensor"
)

// https://github.com/onnx/onnx/blob/main/docs/Operators.md#MaxPool

func init() {
	register("MaxPool", newMaxpool)
}

func newMaxpool() operator {
	return &maxpool{}
}

type maxpool struct {
	window
	ceil bool
}

func (c *maxpool) init(o onnx.Operation) error {
	if err := c.window.init(o); err != nil {
		return err
	}
	if attr, ok := o.Attributes["ceil_mode"]; ok {
		v, ok := attr.(int64)
		if !ok {
			return errors.New("maxpool: ceil_mode is not an integer")
		}
		c.ceil = v != 0
	}
	return nil
}

func (c *maxpool) apply(g *Graph, ns ...*Node) error {
	if len(ns) > 1 {
		return &onnx.ErrNotImplemented{
			Operator: "MaxPool",
			Message:  "second output not yet supported",
		}
	}
	n := ns[0]
	children := getOrderedChildren(g.g, n)
	if err := checkCondition(children, 1); err != nil {
		return err
	}
	x := children[0].gorgoniaNode
	shape := x.Shape()
	if len(shape) < 3 {
		return fmt.Errorf("maxpool: input of shape %v has no spatial dimensions", shape)
	}
	if dt := x.Dtype(); dt != tensor.Float32 && dt != tensor.Float64 {
		return &onnx.ErrNotImplemented{
			Operator: "MaxPool",
			Message:  fmt.Sprintf("type %v is not supported", dt),
		}
	}
	w := c.window
	if err := w.resolve(shape[2:]); err != nil {
		var notImpl *onnx.ErrNotImplemented
		if errors.As(err, &notImpl) {
			notImpl.Operator = "MaxPool"
			return err
		}
		return fmt.Errorf("maxpool: %w", err)
	}
	if c.ceil {
		w.extendEnd(shape[2:])
	}

	var err error
	plain := true
	for _, d := range w.dilation {
		plain = plain && d == 1
	}
	if !plain || len(shape) > 4 {
		n.gorgoniaNode, err = gorgonia.ApplyOp(&maxPoolOp{window: w, rank: len(shape)}, x)
		return err
	}

	oneD := len(shape) == 3
	if oneD {
		w.as2D()
		if x, err = gorgonia.Reshape(x, tensor.Shape{shape[0], shape[1], 1, shape[2]}); err != nil {
			return err
		}
	}
	// Gorgonia takes the padding in pairs, and offsets the window by the second
	// of each.
	pads := []int{w.end[0], w.begin[0], w.end[1], w.begin[1]}
	if x, err = gorgonia.MaxPool2D(x, w.kernel, pads, w.stride); err != nil {
		return err
	}
	if oneD {
		out := x.Shape()
		if x, err = gorgonia.Reshape(x, tensor.Shape{out[0], out[1], out[3]}); err != nil {
			return err
		}
	}
	n.gorgoniaNode = x
	return nil
}

// extendEnd applies ceil_mode by setting the end padding to what the last
// window needs. A window that would start beyond the input and its begin
// padding is dropped.
func (w *window) extendEnd(spatial []int) {
	for i, in := range spatial {
		out := ceilDivInt(in+w.begin[i]+w.end[i]-w.extent(i), w.stride[i]) + 1
		if (out-1)*w.stride[i] >= in+w.begin[i] {
			out--
		}
		w.end[i] = (out-1)*w.stride[i] + w.extent(i) - in - w.begin[i]
		if w.end[i] < 0 {
			w.end[i] = 0
		}
	}
}

// maxPoolOp pools over any number of dimensions and supports dilation, neither
// of which gorgonia.MaxPool2D does.
type maxPoolOp struct {
	pureOp
	newResult
	window
	rank int // of the input
}

func (p *maxPoolOp) Arity() int { return 1 }

func (p *maxPoolOp) Type() hm.Type {
	t := gorgonia.TensorType{Dims: p.rank, Of: hm.TypeVariable('a')}
	return hm.NewFnType(t, t)
}

func (p *maxPoolOp) InferShape(inputs ...gorgonia.DimSizer) (tensor.Shape, error) {
	in, ok := inputs[0].(tensor.Shape)
	if !ok || len(in) != p.rank {
		return nil, fmt.Errorf("%v: unexpected input shape %v", p, inputs[0])
	}
	out := in.Clone()
	for i := range p.kernel {
		room := in[i+2] + p.begin[i] + p.end[i] - p.extent(i)
		if room < 0 {
			return nil, fmt.Errorf("%v: the kernel does not fit an input of shape %v", p, in)
		}
		out[i+2] = room/p.stride[i] + 1
	}
	return out, nil
}

func (p *maxPoolOp) Do(inputs ...gorgonia.Value) (gorgonia.Value, error) {
	return p.UsePreallocDo(nil, inputs...)
}

// UsePreallocDo lets the VM choose the memory of the result.
func (p *maxPoolOp) UsePreallocDo(prealloc gorgonia.Value, inputs ...gorgonia.Value) (gorgonia.Value, error) {
	x, err := denseValue(inputs[0])
	if err != nil {
		return nil, fmt.Errorf("%v: %w", p, err)
	}
	shape, err := p.InferShape(x.Shape())
	if err != nil {
		return nil, err
	}
	out := reuse(prealloc, shape, x.Dtype())
	switch x.Dtype() {
	case tensor.Float32:
		maxPoolPlanes(&p.window, out.Float32s(), x.Float32s(), shape[2:], x.Shape()[2:], float32(math.Inf(-1)))
	case tensor.Float64:
		maxPoolPlanes(&p.window, out.Float64s(), x.Float64s(), shape[2:], x.Shape()[2:], math.Inf(-1))
	default:
		return nil, fmt.Errorf("%v: unsupported type %v", p, x.Dtype())
	}
	return out, nil
}

// maxPoolPlanes pools each channel of each batch item. lowest is returned for a
// window that covers nothing but padding.
func maxPoolPlanes[T float32 | float64](w *window, dst, src []T, outShape, inShape tensor.Shape, lowest T) {
	kernelShape := tensor.Shape(w.kernel)
	at, offset := make([]int, len(outShape)), make([]int, len(outShape))
	for len(dst) > 0 {
		for o := range dst[:outShape.TotalSize()] {
			flatToCoordsInPlace(o, outShape, at)
			best := lowest
		kernel:
			for k := 0; k < kernelShape.TotalSize(); k++ {
				flatToCoordsInPlace(k, kernelShape, offset)
				idx := 0
				for i, size := range inShape {
					pos := at[i]*w.stride[i] - w.begin[i] + offset[i]*w.dilation[i]
					if pos < 0 || pos >= size {
						continue kernel
					}
					idx = idx*size + pos
				}
				if src[idx] > best {
					best = src[idx]
				}
			}
			dst[o] = best
		}
		dst, src = dst[outShape.TotalSize():], src[inShape.TotalSize():]
	}
}

func (p *maxPoolOp) String() string {
	return fmt.Sprintf("MaxPool(kernel: %v, strides: %v, dilations: %v, pads: %v %v)", p.kernel, p.stride, p.dilation, p.begin, p.end)
}
func (p *maxPoolOp) WriteHash(h hash.Hash) { writeString(h, p) }
func (p *maxPoolOp) Hashcode() uint32      { return hashString(p) }
