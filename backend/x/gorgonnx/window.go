package gorgonnx

import (
	"fmt"
	"math"

	"github.com/owulveryck/onnx-go"
)

// window holds the attributes Conv and MaxPool share. Every list has one entry
// per spatial dimension once resolve has run.
type window struct {
	autoPad    string
	kernel     []int
	stride     []int
	dilation   []int
	begin, end []int // padding
	pads       []int // as the model gives it: every begin, then every end
}

func (w *window) init(o onnx.Operation) error {
	if attr, ok := o.Attributes["auto_pad"]; ok {
		if w.autoPad, ok = attr.(string); !ok {
			return fmt.Errorf("%s: auto_pad is not a string", o.Name)
		}
	}
	for name, dst := range map[string]*[]int{
		"kernel_shape": &w.kernel,
		"strides":      &w.stride,
		"dilations":    &w.dilation,
		"pads":         &w.pads,
	} {
		v, err := intsAttribute(o, name)
		if err != nil {
			return err
		}
		*dst = v
	}
	return nil
}

// resolve fills in what the model left out, for an input with these spatial
// dimensions.
func (w *window) resolve(spatial []int) error {
	rank := len(spatial)
	if w.stride == nil {
		w.stride = filled(rank, 1)
	}
	if w.dilation == nil {
		w.dilation = filled(rank, 1)
	}
	if w.pads == nil {
		w.pads = filled(2*rank, 0)
	}
	if len(w.kernel) != rank || len(w.stride) != rank || len(w.dilation) != rank || len(w.pads) != 2*rank {
		return fmt.Errorf("kernel_shape %v, strides %v, dilations %v and pads %v do not fit %d spatial dimensions",
			w.kernel, w.stride, w.dilation, w.pads, rank)
	}
	for i := range spatial {
		if w.kernel[i] < 1 || w.stride[i] < 1 || w.dilation[i] < 1 || w.pads[i] < 0 || w.pads[i+rank] < 0 {
			return fmt.Errorf("invalid kernel_shape %v, strides %v, dilations %v or pads %v", w.kernel, w.stride, w.dilation, w.pads)
		}
		// Kernels check the last element that they read. If computing where it is
		// overflowed, that would not protect the others.
		const most = math.MaxInt / 8
		if w.kernel[i]-1 > most/w.dilation[i] || w.pads[i] > most || w.pads[i+rank] > most {
			return fmt.Errorf("kernel_shape %v, dilations %v or pads %v are too large", w.kernel, w.dilation, w.pads)
		}
	}

	w.begin, w.end = filled(rank, 0), filled(rank, 0)
	switch w.autoPad {
	case "", "NOTSET":
		copy(w.begin, w.pads[:rank])
		copy(w.end, w.pads[rank:])
	case "VALID":
	case "SAME_UPPER", "SAME_LOWER":
		for i, in := range spatial {
			total := (ceilDivInt(in, w.stride[i])-1)*w.stride[i] + w.extent(i) - in
			if total < 0 {
				total = 0
			}
			// An odd one goes at the end for UPPER and at the beginning for LOWER.
			w.begin[i], w.end[i] = total/2, total-total/2
			if w.autoPad == "SAME_LOWER" {
				w.begin[i], w.end[i] = w.end[i], w.begin[i]
			}
		}
	default:
		return &onnx.ErrNotImplemented{Message: "auto_pad " + w.autoPad + " not implemented"}
	}
	return nil
}

// extent is how many elements the kernel spans along a dimension.
func (w *window) extent(i int) int {
	return (w.kernel[i]-1)*w.dilation[i] + 1
}

// as2D turns a window over one dimension into one over two, the first of which
// has a size of 1.
func (w *window) as2D() {
	w.kernel = []int{1, w.kernel[0]}
	w.stride = []int{1, w.stride[0]}
	w.dilation = []int{1, w.dilation[0]}
	w.begin = []int{0, w.begin[0]}
	w.end = []int{0, w.end[0]}
}

func filled(n, value int) []int {
	s := make([]int, n)
	for i := range s {
		s[i] = value
	}
	return s
}
