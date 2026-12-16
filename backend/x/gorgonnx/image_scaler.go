package gorgonnx

import (
	"errors"
	"fmt"
	"hash"

	"github.com/chewxy/hm"
	"github.com/owulveryck/onnx-go"
	"gorgonia.org/gorgonia"
	"gorgonia.org/tensor"
)

type imageScaler struct {
	pureOp
	bias  []float32
	scale float32
}

func (i *imageScaler) Arity() int {
	return 1
}

func (i *imageScaler) Type() hm.Type {
	a := hm.TypeVariable('a')
	return hm.NewFnType(a, a)
}

func (i *imageScaler) InferShape(inputs ...gorgonia.DimSizer) (tensor.Shape, error) {
	if inputs[0] == nil {
		return nil, errors.New("imageScaler: infershape failed, nil shape")
	}

	return inputs[0].(tensor.Shape), nil
}

func (i *imageScaler) Do(values ...gorgonia.Value) (gorgonia.Value, error) {
	if len(values) != i.Arity() {
		return nil, errors.New("bad arity for fastBatchnorm")
	}
	x, err := denseValue(values[0])
	if err != nil {
		return nil, fmt.Errorf("imageScaler: %w", err)
	}
	if x.Dtype() != tensor.Float32 || x.Dims() != 4 || x.Shape()[1] != len(i.bias) {
		return nil, fmt.Errorf("imageScaler: unexpected input %v%v for %d channels", x.Dtype(), x.Shape(), len(i.bias))
	}
	out := tensor.New(tensor.WithShape(x.Shape().Clone()...), tensor.Of(tensor.Float32))
	src, dst := x.Float32s(), out.Float32s()
	plane := x.Shape()[2] * x.Shape()[3]
	for k, v := range src {
		dst[k] = i.scale*v + i.bias[k/plane%len(i.bias)]
	}
	return out, nil
}

func (i *imageScaler) WriteHash(h hash.Hash) { writeString(h, i) }
func (i *imageScaler) Hashcode() uint32      { return hashString(i) }

func (i *imageScaler) String() string {
	return fmt.Sprintf("ImageScaler(%v, %v)", i.scale, i.bias)
}

func init() {
	register("ImageScaler", newImageScaler)
}

func newImageScaler() operator {
	return &imageScaler{}
}

func (i *imageScaler) apply(g *Graph, ns ...*Node) error {
	n := ns[0]
	children := getOrderedChildren(g.g, n)
	if len(children) != 1 {
		return errors.New("ImageScaler: bad number of children")
	}
	x := children[0].gorgoniaNode
	if x.Dtype() != tensor.Float32 {
		return &onnx.ErrNotImplemented{
			Operator: "ImageScaler",
			Message:  "Only float32 is supported",
		}
	}
	if len(x.Shape()) != 4 {
		return errors.New("Expected a 4D tensor [N,C,H,W]")
	}
	if len(i.bias) != x.Shape()[1] {
		return errors.New("bias should be the same size as the channel")
	}
	var err error
	n.gorgoniaNode, err = gorgonia.ApplyOp(i, x)
	return err
}

func (i *imageScaler) init(o onnx.Operation) error {
	i.scale = 1

	bias, ok := o.Attributes["bias"]
	if !ok {
		return errors.New("imageScaler: expected bias attribute is not found")
	}
	err := errors.New("bias in not a []float32")
	if bias, ok := bias.([]float32); ok {
		i.bias = []float32(bias)
		err = nil
	}
	if err != nil {
		return err
	}

	if scale, ok := o.Attributes["scale"]; ok {
		err = errors.New("scale in not a float32")
		if scale, ok := scale.(float32); ok {
			i.scale = scale
			err = nil
		}
	}
	return err
}
