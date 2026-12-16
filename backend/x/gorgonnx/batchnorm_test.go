package gorgonnx

import (
	"testing"

	"github.com/stretchr/testify/assert"
	"gorgonia.org/gorgonia"
	"gorgonia.org/tensor"
)

func TestBatchnorm_channels(t *testing.T) {
	vector := func(n int) tensor.Tensor {
		return tensor.New(tensor.WithShape(n), tensor.Of(tensor.Float32))
	}
	op := &batchnormOp{epsilon: 1e-5, rank: 4}
	x := tensor.New(tensor.WithShape(1, 3, 1, 2), tensor.Of(tensor.Float32))
	if _, err := op.Do(x, vector(3), vector(3), vector(3), vector(3)); err != nil {
		t.Fatal(err)
	}
	if _, err := op.Do(x, vector(2), vector(2), vector(2), vector(2)); err == nil {
		t.Fatal("should have triggered an error")
	}
}

func TestBatchnorm_float32(t *testing.T) {
	xT := tensor.New(
		tensor.WithShape(1, 2, 1, 3),
		tensor.WithBacking([]float32{-1, 0, 1, 2, 3, 4}),
	)

	scaleT := tensor.New(
		tensor.WithShape(2),
		tensor.WithBacking([]float32{1, 1.5}),
	)

	biasT := tensor.New(
		tensor.WithShape(2),
		tensor.WithBacking([]float32{0, 1}),
	)

	meanT := tensor.New(
		tensor.WithShape(2),
		tensor.WithBacking([]float32{0, 3}),
	)

	varT := tensor.New(
		tensor.WithShape(2),
		tensor.WithBacking([]float32{1, 1.5}),
	)
	expectedT := tensor.New(
		tensor.WithShape(1, 2, 1, 3),
		tensor.WithBacking([]float32{-0.999995, 0, 0.999995, -0.22474074, 1, 2.2247407}),
	)

	g := gorgonia.NewGraph()
	xN := gorgonia.NodeFromAny(g, xT, gorgonia.WithName("x"))
	scaleN := gorgonia.NodeFromAny(g, scaleT, gorgonia.WithName("scale"))
	biasN := gorgonia.NodeFromAny(g, biasT, gorgonia.WithName("bias"))
	meanN := gorgonia.NodeFromAny(g, meanT, gorgonia.WithName("mean"))
	varN := gorgonia.NodeFromAny(g, varT, gorgonia.WithName("var"))
	batchNormOp := &batchnormOp{epsilon: 1e-5, rank: 4}

	output, err := gorgonia.ApplyOp(batchNormOp, xN, scaleN, biasN, meanN, varN)
	if err != nil {
		t.Fatal(err)
	}

	m := gorgonia.NewTapeMachine(g)
	err = m.RunAll()
	if err != nil {
		t.Fatal(err)
	}

	if len(output.Shape()) != len(expectedT.Shape()) {
		t.Fatalf("wrong dimension, got %v, expect %v", output.Shape(), expectedT.Shape())
	}
	for i := range output.Shape() {
		if output.Shape()[i] != expectedT.Shape()[i] {
			t.Fatalf("wrong dimension, got %v, expect %v", output.Shape(), expectedT.Shape())
		}
	}
	assert.InDeltaSlice(t, output.Value().Data(), expectedT.Data(), 1e-6)
}
func TestBatchnorm_float64(t *testing.T) {
	xT := tensor.New(
		tensor.WithShape(1, 2, 1, 3),
		tensor.WithBacking([]float64{-1, 0, 1, 2, 3, 4}),
	)

	scaleT := tensor.New(
		tensor.WithShape(2),
		tensor.WithBacking([]float64{1, 1.5}),
	)

	biasT := tensor.New(
		tensor.WithShape(2),
		tensor.WithBacking([]float64{0, 1}),
	)

	meanT := tensor.New(
		tensor.WithShape(2),
		tensor.WithBacking([]float64{0, 3}),
	)

	varT := tensor.New(
		tensor.WithShape(2),
		tensor.WithBacking([]float64{1, 1.5}),
	)
	expectedT := tensor.New(
		tensor.WithShape(1, 2, 1, 3),
		tensor.WithBacking([]float64{-0.999995, 0, 0.999995, -0.22474074, 1, 2.2247407}),
	)

	g := gorgonia.NewGraph()
	xN := gorgonia.NodeFromAny(g, xT, gorgonia.WithName("x"))
	scaleN := gorgonia.NodeFromAny(g, scaleT, gorgonia.WithName("scale"))
	biasN := gorgonia.NodeFromAny(g, biasT, gorgonia.WithName("bias"))
	meanN := gorgonia.NodeFromAny(g, meanT, gorgonia.WithName("mean"))
	varN := gorgonia.NodeFromAny(g, varT, gorgonia.WithName("var"))
	batchNormOp := &batchnormOp{epsilon: 1e-5, rank: 4}

	output, err := gorgonia.ApplyOp(batchNormOp, xN, scaleN, biasN, meanN, varN)
	if err != nil {
		t.Fatal(err)
	}

	m := gorgonia.NewTapeMachine(g)
	err = m.RunAll()
	if err != nil {
		t.Fatal(err)
	}

	if len(output.Shape()) != len(expectedT.Shape()) {
		t.Fatalf("wrong dimension, got %v, expect %v", output.Shape(), expectedT.Shape())
	}
	for i := range output.Shape() {
		if output.Shape()[i] != expectedT.Shape()[i] {
			t.Fatalf("wrong dimension, got %v, expect %v", output.Shape(), expectedT.Shape())
		}
	}
	assert.InDeltaSlice(t, output.Value().Data(), expectedT.Data(), 1e-6)
}
