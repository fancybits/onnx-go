package gorgonnx

import (
	"errors"
	"fmt"

	"github.com/owulveryck/onnx-go"
	"gorgonia.org/gorgonia"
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
	n.gorgoniaNode, err = gorgonia.Transpose(children[0].gorgoniaNode, perm...)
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
