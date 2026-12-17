package gorgonnx

import (
	"fmt"

	"github.com/owulveryck/onnx-go"
	"gorgonia.org/gorgonia"
	"gorgonia.org/tensor"
)

// https://github.com/onnx/onnx/blob/main/docs/Operators.md#Split
//
// The sizes come from the split input (opset 13 and later) or the split
// attribute (before that). Without either the outputs are equal, except that
// the num_outputs attribute (opset 18) allows a smaller last one.

func init() {
	register("Split", newSplit)
}

type split struct {
	axis        int
	sizes       []int
	allowUneven bool
}

func newSplit() operator {
	return &split{}
}

func (s *split) init(o onnx.Operation) error {
	s.axis = 0
	if v, ok := o.Attributes["axis"]; ok {
		i, ok := v.(int64)
		if !ok {
			return fmt.Errorf("split: axis is not an int64")
		}
		s.axis = int(i)
	}
	_, s.allowUneven = o.Attributes["num_outputs"]
	var err error
	s.sizes, err = intsAttribute(o, "split")
	return err
}

// outputSizes returns the size of each output along the split axis, and
// whether that is fixed at compile time.
func (s *split) outputSizes(sizesNode *Node, dim, outputs int) ([]int, bool, error) {
	sizes, isConst := s.sizes, true
	if sizesNode != nil {
		// The sizes determine the output shapes, so they have to be readable
		// at build time whatever their provenance.
		t := staticTensorFromNode(sizesNode)
		if t == nil {
			return nil, false, &onnx.ErrNotImplemented{
				Operator: "Split",
				Message:  "split: the sizes are not known at graph build time",
			}
		}
		sizes, isConst = nil, isConstNode(sizesNode)
		for _, v := range tensorToInt64Slice(t) {
			sizes = append(sizes, int(v))
		}
	}
	if sizes == nil {
		if dim%outputs != 0 && !s.allowUneven {
			return nil, false, fmt.Errorf("split: dimension of size %d not divisible by %d outputs", dim, outputs)
		}
		size, left := ceilDivInt(dim, outputs), dim
		for i := 0; i < outputs; i++ {
			if left < size {
				size = left
			}
			sizes = append(sizes, size)
			left -= size
		}
		return sizes, true, nil
	}
	total := 0
	for _, size := range sizes {
		if size < 0 {
			return nil, false, fmt.Errorf("split: negative size in %v", sizes)
		}
		total += size
	}
	if len(sizes) != outputs || total != dim {
		return nil, false, fmt.Errorf("split: sizes %v do not fit %d outputs of a dimension of size %d", sizes, outputs, dim)
	}
	return sizes, isConst, nil
}

func (s *split) apply(g *Graph, ns ...*Node) error {
	// All outputs share an identical edge to the single data input, so any
	// of the output nodes yields the same children slice.
	children := getChildrenByInputIndex(g.g, ns[0])
	data := children[0]
	if data == nil || data.gorgoniaNode == nil {
		return fmt.Errorf("split: data input is missing")
	}

	var shape tensor.Shape
	if t := constTensorFromNode(data); t != nil {
		shape = t.Shape()
	} else {
		shape = data.gorgoniaNode.Shape()
	}
	axis := s.axis
	if axis < 0 {
		axis += len(shape)
	}
	if axis < 0 || axis >= len(shape) {
		return fmt.Errorf("split: axis %d out of range for rank %d", s.axis, len(shape))
	}
	sizes, sizesConst, err := s.outputSizes(children[1], shape[axis], len(ns))
	if err != nil {
		return err
	}

	// Fold only a genuine constant. A node carrying a tensor is not evidence
	// of one: a graph input carries a placeholder, which SetInput may already
	// have filled with this run's data before the graph is built, and folding
	// that bakes it in for every later run. Anything else goes down the
	// symbolic path, which computes the same result at run time.
	var dataTensor tensor.Tensor
	if isConstNode(data) {
		dataTensor = data.t
	}
	start := 0
	for i, out := range ns {
		starts := []int64{int64(start)}
		start += sizes[i]
		ends := []int64{int64(start)}
		axes := []int64{int64(axis)}
		steps := []int64{1}
		if dataTensor != nil {
			dataD, ok := dataTensor.(*tensor.Dense)
			if !ok {
				return fmt.Errorf("split: data must be a dense tensor")
			}
			result, err := doSlice(nil, dataD, starts, ends, axes, steps)
			if err != nil {
				return fmt.Errorf("split constant: %w", err)
			}
			out.t = result
			out.constant = sizesConst
			out.gorgoniaNode = gorgonia.NodeFromAny(g.exprgraph, result, gorgonia.WithName(getUniqNodeName("split_const")))
		} else {
			op := &sliceOp{starts: starts, ends: ends, axes: axes, steps: steps}
			out.gorgoniaNode, err = gorgonia.ApplyOp(op, data.gorgoniaNode)
			if err != nil {
				return err
			}
		}
	}
	return nil
}
