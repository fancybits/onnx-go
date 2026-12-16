package gorgonnx

import (
	"errors"
	"fmt"

	"github.com/owulveryck/onnx-go"
	"gorgonia.org/gorgonia"
	"gorgonia.org/tensor"
)

func init() {
	register("GlobalAveragePool", newGAP)
}

func newGAP() operator {
	return &gap{}
}

type gap struct{}

func (g *gap) apply(gg *Graph, ns ...*Node) error {
	n := ns[0]
	children := getOrderedChildren(gg.g, n)
	if len(children) != 1 {
		return errors.New("GlobalAveragePool: bad arity")
	}

	input := children[0].gorgoniaNode
	dims := input.Dims()
	inputShape := input.Shape()

	// GlobalAveragePool pools over all spatial dimensions
	// For 4D input (N, C, H, W): pool over H, W (axes 2, 3) -> output (N, C, 1, 1)
	// For any other rank (N, C, D1, ..., Dn): likewise -> output (N, C, 1, ..., 1)
	// For 2D input (N, C): pool over C (axis 1) -> output (N, 1)

	switch dims {
	case 4:
		// Use Gorgonia's built-in for 4D
		var err error
		n.gorgoniaNode, err = gorgonia.GlobalAveragePool2D(input)
		return err
	case 2:
		// For 2D, compute mean over the last axis (axis 1)
		meanNode, err := gorgonia.Mean(input, 1)
		if err != nil {
			return err
		}
		// Reshape from (N,) to (N, 1)
		newShape := []int{inputShape[0], 1}
		n.gorgoniaNode, err = gorgonia.Reshape(meanNode, newShape)
		return err
	case 0, 1:
		return fmt.Errorf("GlobalAveragePool: unsupported input dimensions %d", dims)
	default:
		// Fold the spatial dimensions into one and average over that.
		outShape := make(tensor.Shape, dims)
		spatial := 1
		for i := range outShape {
			outShape[i] = 1
			if i >= 2 {
				spatial *= inputShape[i]
			}
		}
		copy(outShape, inputShape[:2])
		flat, err := gorgonia.Reshape(input, tensor.Shape{inputShape[0], inputShape[1], spatial})
		if err != nil {
			return err
		}
		mean, err := gorgonia.Mean(flat, 2)
		if err != nil {
			return err
		}
		n.gorgoniaNode, err = gorgonia.Reshape(mean, outShape)
		return err
	}
}

func (*gap) init(onnx.Operation) error {
	return nil
}
