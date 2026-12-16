package gorgonnx

import (
	"errors"
	"fmt"
	"hash"

	"github.com/chewxy/hm"
	"github.com/owulveryck/onnx-go"
	"gorgonia.org/gorgonia"
	nnops "gorgonia.org/gorgonia/ops/nn"
	"gorgonia.org/tensor"
)

func init() {
	register("Conv", newConv)
}

func newConv() operator {
	return &conv{}
}

// conv to be compatible with:
//    https://github.com/onnx/onnx/blob/master/docs/Operators.md#Conv
// and
//    https://godoc.org/gorgonia.org/gorgonia#Conv2d
// test with go test -run=TestONNX/Conv
type conv struct {
	window
	group int
}

func (c *conv) init(o onnx.Operation) error {
	c.group = 1
	if attr, ok := o.Attributes["group"]; ok {
		group, ok := attr.(int64)
		if !ok || group < 1 {
			return fmt.Errorf("conv: invalid group %v", attr)
		}
		c.group = int(group)
	}
	return c.window.init(o)
}

func (c *conv) apply(g *Graph, ns ...*Node) error {
	n := ns[0]
	children := getOrderedChildren(g.g, n)
	if len(children) < 2 || len(children) > 3 {
		return errors.New("Conv: bad arity")
	}
	if err := checkForNil(children); err != nil {
		return err
	}
	x, filter := children[0].gorgoniaNode, children[1].gorgoniaNode
	shape, filterShape := x.Shape(), filter.Shape()
	if len(shape) < 3 || len(filterShape) != len(shape) {
		return &errOp{"conv", fmt.Errorf("input of shape %v does not go with a filter of shape %v", shape, filterShape)}
	}
	if len(shape) > 4 {
		return &onnx.ErrNotImplemented{
			Operator: "Conv",
			Message:  fmt.Sprintf("%d spatial dimensions are not supported", len(shape)-2),
		}
	}

	// On a copy, as it depends on the shapes of this graph.
	w := c.window
	if w.kernel == nil {
		w.kernel = filterShape[2:].Clone()
	}
	if err := w.resolve(shape[2:]); err != nil {
		var notImpl *onnx.ErrNotImplemented
		if errors.As(err, &notImpl) {
			notImpl.Operator = "Conv"
			return err
		}
		return &errOp{"conv", err}
	}

	var err error
	oneD := len(shape) == 3
	if oneD {
		w.as2D()
		if x, err = gorgonia.Reshape(x, tensor.Shape{shape[0], shape[1], 1, shape[2]}); err != nil {
			return &errOp{"conv", err}
		}
		if filter, err = gorgonia.Reshape(filter, tensor.Shape{filterShape[0], filterShape[1], 1, filterShape[2]}); err != nil {
			return &errOp{"conv", err}
		}
	}
	// Gorgonia pads both sides by the same amount.
	if w.begin[0] != w.end[0] || w.begin[1] != w.end[1] {
		if x, err = gorgonia.ApplyOp(&padPlanesOp{begin: w.begin, end: w.end}, x); err != nil {
			return &errOp{"conv", err}
		}
		w.begin = []int{0, 0}
	}

	var convN *gorgonia.Node

	if c.group > 1 {
		// Grouped convolution: split input and filter, apply conv per group, concatenate
		convN, err = c.applyGroupedConv(&w, x, filter)
		if err != nil {
			return &errOp{"conv", err}
		}
	} else {
		// Standard convolution
		convN, err = nnops.Conv2d(
			x,
			filter,
			w.kernel,
			w.begin,
			w.stride,
			w.dilation)
		if err != nil {
			return &errOp{"conv", err}
		}
	}

	if len(children) == 3 {
		b, err := gorgonia.Reshape(children[2].gorgoniaNode, []int{1, children[2].gorgoniaNode.Shape()[0], 1, 1})
		if err != nil {
			return &errOp{
				"conv",
				err,
			}
		}
		convA, ba, err := gorgonia.Broadcast(convN, b, gorgonia.NewBroadcastPattern(nil, []byte{0, 2, 3}))
		if err != nil {
			return &errOp{
				"conv",
				err,
			}
		}
		convN, err = gorgonia.Add(convA, ba)
		if err != nil {
			return &errOp{
				"conv",
				err,
			}
		}
	}
	if oneD {
		out := convN.Shape()
		if convN, err = gorgonia.Reshape(convN, tensor.Shape{out[0], out[1], out[3]}); err != nil {
			return &errOp{"conv", err}
		}
	}
	n.gorgoniaNode = convN
	return nil
}

// applyGroupedConv implements grouped convolution by splitting input and filter,
// applying separate convolutions per group, and concatenating the results.
// This handles depthwise convolutions (group == in_channels) and general grouped convolutions.
func (c *conv) applyGroupedConv(w *window, input, filter *gorgonia.Node) (*gorgonia.Node, error) {
	inputShape := input.Shape()
	filterShape := filter.Shape()

	if inputShape.Dims() != 4 {
		return nil, fmt.Errorf("grouped conv: input should be 4D, got %dD (shape=%v)", inputShape.Dims(), inputShape)
	}
	if filterShape.Dims() != 4 {
		return nil, fmt.Errorf("grouped conv: filter should be 4D, got %dD (shape=%v)", filterShape.Dims(), filterShape)
	}

	// Input shape: (N, C_in, H, W)
	// Filter shape: (C_out, C_in/group, Kh, Kw)
	inChannels := inputShape[1]
	outChannels := filterShape[0]
	channelsPerGroupIn := inChannels / c.group
	channelsPerGroupOut := outChannels / c.group

	// Validate dimensions
	if inChannels%c.group != 0 {
		return nil, errors.New("Conv: input channels must be divisible by group")
	}
	if outChannels%c.group != 0 {
		return nil, errors.New("Conv: output channels must be divisible by group")
	}

	groupOutputs := make([]*gorgonia.Node, c.group)

	for grp := 0; grp < c.group; grp++ {
		// Slice input channels for this group
		inStart := grp * channelsPerGroupIn
		inEnd := inStart + channelsPerGroupIn

		inputSlice, err := sliceAxis(input, 1, inStart, inEnd)
		if err != nil {
			return nil, fmt.Errorf("slicing input: %w", err)
		}

		// Slice filter for this group
		outStart := grp * channelsPerGroupOut
		outEnd := outStart + channelsPerGroupOut

		filterSlice, err := sliceAxis(filter, 0, outStart, outEnd)
		if err != nil {
			return nil, fmt.Errorf("slicing filter: %w", err)
		}

		// Apply convolution for this group
		groupConv, err := nnops.Conv2d(
			inputSlice,
			filterSlice,
			w.kernel,
			w.begin,
			w.stride,
			w.dilation)
		if err != nil {
			return nil, fmt.Errorf("group %d: inputSlice=%v, filterSlice=%v, kernelShape=%v: %w",
				grp, inputSlice.Shape(), filterSlice.Shape(), w.kernel, err)
		}

		groupOutputs[grp] = groupConv
	}

	// Concatenate all group outputs along channel axis
	result, err := gorgonia.Concat(1, groupOutputs...)
	if err != nil {
		return nil, err
	}

	return result, nil
}

// sliceAxis takes elements start to end of one dimension and keeps the others,
// also where gorgonia.Slice drops the dimension for being 1 long.
func sliceAxis(x *gorgonia.Node, axis, start, end int) (*gorgonia.Node, error) {
	shape := x.Shape().Clone()
	shape[axis] = end - start
	if shape.TotalSize() == 1 {
		// gorgonia.Slice fails when it arrives at a scalar.
		return gorgonia.ApplyOp(&sliceOp{
			starts: []int64{int64(start)},
			ends:   []int64{int64(end)},
			axes:   []int64{int64(axis)},
			steps:  []int64{1},
		}, x)
	}
	slices := make([]tensor.Slice, len(shape))
	slices[axis] = tensor.S(start, end)
	sliced, err := gorgonia.Slice(x, slices...)
	if err != nil || sameDims(sliced.Shape(), shape) {
		return sliced, err
	}
	return gorgonia.Reshape(sliced, shape)
}

// padPlanesOp surrounds the last two dimensions of a 4-D tensor with zeros.
type padPlanesOp struct {
	pureOp
	begin, end []int
}

func (p *padPlanesOp) Arity() int { return 1 }

func (p *padPlanesOp) Type() hm.Type {
	t := gorgonia.TensorType{Dims: 4, Of: hm.TypeVariable('a')}
	return hm.NewFnType(t, t)
}

func (p *padPlanesOp) InferShape(inputs ...gorgonia.DimSizer) (tensor.Shape, error) {
	in, ok := inputs[0].(tensor.Shape)
	if !ok || len(in) != 4 {
		return nil, fmt.Errorf("%v: unexpected input shape %v", p, inputs[0])
	}
	return tensor.Shape{in[0], in[1], p.begin[0] + in[2] + p.end[0], p.begin[1] + in[3] + p.end[1]}, nil
}

func (p *padPlanesOp) Do(inputs ...gorgonia.Value) (gorgonia.Value, error) {
	x, err := denseValue(inputs[0])
	if err != nil {
		return nil, fmt.Errorf("%v: %w", p, err)
	}
	shape, err := p.InferShape(x.Shape())
	if err != nil {
		return nil, err
	}
	out := tensor.New(tensor.WithShape(shape...), tensor.Of(x.Dtype()))
	switch x.Dtype() {
	case tensor.Float32:
		padPlanes(out.Float32s(), x.Float32s(), shape, x.Shape(), p.begin)
	case tensor.Float64:
		padPlanes(out.Float64s(), x.Float64s(), shape, x.Shape(), p.begin)
	default:
		return nil, fmt.Errorf("%v: unsupported type %v", p, x.Dtype())
	}
	return out, nil
}

func padPlanes[T float32 | float64](dst, src []T, outShape, inShape tensor.Shape, begin []int) {
	height, width := inShape[2], inShape[3]
	for row := 0; row < inShape.TotalSize()/width; row++ {
		plane, y := row/height, row%height
		at := (plane*outShape[2]+begin[0]+y)*outShape[3] + begin[1]
		copy(dst[at:at+width], src[row*width:])
	}
}

func (p *padPlanesOp) String() string        { return fmt.Sprintf("Pad(%v, %v)", p.begin, p.end) }
func (p *padPlanesOp) WriteHash(h hash.Hash) { writeString(h, p) }
func (p *padPlanesOp) Hashcode() uint32      { return hashString(p) }
