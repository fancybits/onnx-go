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

func init() {
	register("Transpose", newTranspose)
}

func newTranspose() operator {
	return &transpose{}
}

// transpose to be compatible with:
//    https://github.com/onnx/onnx/blob/master/docs/Operators.md#Transpose
// and
//    https://godoc.org/gorgonia.org/gorgonia#Transpose
// test with go test -run=TestONNX/Transpose
type transpose struct {
	perm []int64
}

func (t *transpose) apply(g *Graph, ns ...*Node) error {
	n := ns[0]
	children := getOrderedChildren(g.g, n)
	var err error
	if len(children) != 1 {
		return errors.New("Transpose: bad arity")
	}
	rank := children[0].gorgoniaNode.Dims()
	perm := make([]int, rank)
	if t.perm == nil {
		// The default is to reverse the dimensions.
		for i := range perm {
			perm[i] = rank - 1 - i
		}
	} else {
		if len(t.perm) != rank {
			return fmt.Errorf("transpose: perm %v does not fit an input of %d dimensions", t.perm, rank)
		}
		for i := range perm {
			perm[i] = int(t.perm[i])
		}
	}
	if rank < 2 {
		return (&identity{}).apply(g, ns...)
	}
	n.gorgoniaNode, err = transposeNode(children[0].gorgoniaNode, perm)
	return err
}

func (t *transpose) init(o onnx.Operation) error {
	var ok bool
	var perm interface{}
	if perm, ok = o.Attributes["perm"]; !ok {
		return nil
	}
	if t.perm, ok = perm.([]int64); !ok {
		return errors.New("transpose: perm is not an array of int")
	}
	return nil
}

// transposeNode returns x with its dimensions in another order: dimension i of the
// result is dimension perm[i] of x.
func transposeNode(x *gorgonia.Node, perm []int) (*gorgonia.Node, error) {
	seen := make([]bool, x.Dims())
	same := true
	for i, p := range perm {
		if p < 0 || p >= len(seen) || seen[p] {
			return nil, fmt.Errorf("transpose: %v is not an order of %d dimensions", perm, len(seen))
		}
		seen[p] = true
		same = same && p == i
	}
	if same {
		return x, nil
	}
	return gorgonia.ApplyOp(&transposeOp{perm: perm}, x)
}

// transposeOp reorders dimensions. Gorgonia has one too, which looks up the
// position of every element and then copies all of them a second time.
type transposeOp struct {
	pureOp
	newResult
	perm []int
}

func (t *transposeOp) Arity() int { return 1 }

func (t *transposeOp) Type() hm.Type {
	a := hm.TypeVariable('a')
	return hm.NewFnType(a, a)
}

func (t *transposeOp) InferShape(inputs ...gorgonia.DimSizer) (tensor.Shape, error) {
	shape, ok := inputs[0].(tensor.Shape)
	if !ok || len(shape) != len(t.perm) {
		return nil, fmt.Errorf("%v: unexpected input shape %v", t, inputs[0])
	}
	out := make(tensor.Shape, len(shape))
	for i, p := range t.perm {
		out[i] = shape[p]
	}
	return out, nil
}

func (t *transposeOp) Do(inputs ...gorgonia.Value) (gorgonia.Value, error) {
	return t.UsePreallocDo(nil, inputs...)
}

// UsePreallocDo lets the VM choose the memory of the result.
func (t *transposeOp) UsePreallocDo(prealloc gorgonia.Value, inputs ...gorgonia.Value) (gorgonia.Value, error) {
	x, err := denseValue(inputs[0])
	if err != nil {
		return nil, fmt.Errorf("%v: %w", t, err)
	}
	shape, err := t.InferShape(x.Shape())
	if err != nil {
		return nil, err
	}
	out := reuse(prealloc, shape, x.Dtype())
	if shape.TotalSize() == 0 {
		return out, nil
	}
	stride, strides := 1, make([]int, len(shape)) // of x
	for i := len(strides) - 1; i >= 0; i-- {
		strides[i] = stride
		stride *= x.Shape()[i]
	}
	steps := make([]int, len(shape))
	for i, p := range t.perm {
		steps[i] = strides[p]
	}
	if !copyStrided(out.Data(), x.Data(), shape, 0, steps) {
		return nil, fmt.Errorf("%v: unsupported type %v", t, x.Dtype())
	}
	return out, nil
}

func (t *transposeOp) String() string        { return fmt.Sprintf("Transpose%v", t.perm) }
func (t *transposeOp) WriteHash(h hash.Hash) { writeString(h, t) }
func (t *transposeOp) Hashcode() uint32      { return hashString(t) }
