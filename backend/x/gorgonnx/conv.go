package gorgonnx

import (
	"errors"
	"fmt"
	"hash"

	"github.com/chewxy/hm"
	"github.com/owulveryck/onnx-go"
	"github.com/owulveryck/onnx-go/internal/kernel"
	"gorgonia.org/gorgonia"
	"gorgonia.org/tensor"
)

func init() {
	register("Conv", newConv)
}

func newConv() operator {
	return &conv{}
}

// conv to be compatible with:
//
//	https://github.com/onnx/onnx/blob/master/docs/Operators.md#Conv
//
// and
//
//	https://godoc.org/gorgonia.org/gorgonia#Conv2d
//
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

	op := &convOp{window: w, group: c.group, constant: true, threads: g.threads}
	inputs := []*gorgonia.Node{x, filter}
	if len(children) == 3 {
		inputs = append(inputs, children[2].gorgoniaNode)
		op.bias = true
	}
	for _, child := range children[1:] {
		op.constant = op.constant && isConstNode(child)
	}
	out, err := gorgonia.ApplyOp(op, inputs...)
	if err != nil {
		return &errOp{"conv", err}
	}
	if oneD {
		s := out.Shape()
		if out, err = gorgonia.Reshape(out, tensor.Shape{s[0], s[1], s[3]}); err != nil {
			return &errOp{"conv", err}
		}
	}
	n.gorgoniaNode = out
	return nil
}

// convOp convolves x (N, C, H, W) with a filter (Out, C/group, KH, KW) and adds
// a bias (Out) if it has one.
type convOp struct {
	pureOp
	newResult
	window
	group    int
	bias     bool
	constant bool // the filter and the bias are the same in every run
	threads  *threads

	conv32 *kernel.Conv[float32]
	conv64 *kernel.Conv[float64]
}

func (c *convOp) Arity() int {
	if c.bias {
		return 3
	}
	return 2
}

func (c *convOp) Type() hm.Type {
	a := hm.TypeVariable('a')
	t := gorgonia.TensorType{Dims: 4, Of: a}
	if c.bias {
		return hm.NewFnType(t, t, gorgonia.TensorType{Dims: 1, Of: a}, t)
	}
	return hm.NewFnType(t, t, t)
}

func (c *convOp) InferShape(inputs ...gorgonia.DimSizer) (tensor.Shape, error) {
	shapes := make([]tensor.Shape, len(inputs))
	for i, in := range inputs {
		var ok bool
		if shapes[i], ok = in.(tensor.Shape); !ok {
			return nil, fmt.Errorf("%v: unexpected input shape %v", c, in)
		}
	}
	s, err := c.shape(shapes...)
	if err != nil {
		return nil, err
	}
	return tensor.Shape{s.N, s.Out, s.OH, s.OW}, nil
}

// shape checks that the inputs fit together and works out the output.
func (c *convOp) shape(inputs ...tensor.Shape) (kernel.Shape, error) {
	x, f := inputs[0], inputs[1]
	s := kernel.Shape{
		N: x[0], C: x[1], H: x[2], W: x[3],
		Out: f[0], KH: f[2], KW: f[3],
		Group: c.group,
		PadH:  c.begin[0], PadW: c.begin[1],
		StrideH: c.stride[0], StrideW: c.stride[1],
		DilationH: c.dilation[0], DilationW: c.dilation[1],
	}
	if f[2] != c.kernel[0] || f[3] != c.kernel[1] {
		return s, fmt.Errorf("a filter of shape %v does not have a kernel of %v", f, c.kernel)
	}
	if s.C%s.Group != 0 || s.Out%s.Group != 0 || f[1] != s.C/s.Group {
		return s, fmt.Errorf("a filter of shape %v does not go with an input of shape %v in %d groups", f, x, s.Group)
	}
	if c.bias && inputs[2].TotalSize() != s.Out {
		return s, fmt.Errorf("a bias of shape %v does not go with %d output channels", inputs[2], s.Out)
	}
	h, w := s.H+c.begin[0]+c.end[0]-c.extent(0), s.W+c.begin[1]+c.end[1]-c.extent(1)
	if h < 0 || w < 0 {
		return s, fmt.Errorf("a filter of shape %v with dilations %v is larger than the padded input of shape %v", f, c.dilation, x)
	}
	s.OH, s.OW = h/s.StrideH+1, w/s.StrideW+1
	return s, nil
}

func (c *convOp) Do(inputs ...gorgonia.Value) (gorgonia.Value, error) {
	return c.UsePreallocDo(nil, inputs...)
}

// UsePreallocDo lets the VM choose the memory of the result.
func (c *convOp) UsePreallocDo(prealloc gorgonia.Value, inputs ...gorgonia.Value) (gorgonia.Value, error) {
	in, shapes := make([]*tensor.Dense, len(inputs)), make([]tensor.Shape, len(inputs))
	for i, v := range inputs {
		var err error
		if in[i], err = denseValue(v); err != nil {
			return nil, fmt.Errorf("%v: %w", c, err)
		}
		shapes[i] = in[i].Shape()
	}
	s, err := c.shape(shapes...)
	if err != nil {
		return nil, fmt.Errorf("%v: %w", c, err)
	}
	out := reuse(prealloc, tensor.Shape{s.N, s.Out, s.OH, s.OW}, in[0].Dtype())
	switch in[0].Dtype() {
	case tensor.Float32:
		convolve(c, &c.conv32, s, out, in, (*tensor.Dense).Float32s)
	case tensor.Float64:
		convolve(c, &c.conv64, s, out, in, (*tensor.Dense).Float64s)
	default:
		return nil, fmt.Errorf("%v: unsupported type %v", c, in[0].Dtype())
	}
	return out, nil
}

func convolve[T kernel.Float](c *convOp, conv **kernel.Conv[T], s kernel.Shape, out *tensor.Dense, in []*tensor.Dense, data func(*tensor.Dense) []T) {
	if *conv == nil || !c.constant {
		var bias []T
		if c.bias {
			bias = data(in[2])
		}
		*conv = kernel.NewConv(s, data(in[1]), bias)
	}
	(*conv).Run(c.threads.count(), data(out), data(in[0]))
}

func (c *convOp) String() string {
	return fmt.Sprintf("Conv(kernel %v, pads %v %v, strides %v, dilations %v, group %d, bias %t, constant %t)",
		c.kernel, c.begin, c.end, c.stride, c.dilation, c.group, c.bias, c.constant)
}
func (c *convOp) WriteHash(h hash.Hash) { writeString(h, c) }
func (c *convOp) Hashcode() uint32      { return hashString(c) }
