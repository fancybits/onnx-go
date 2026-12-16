package gorgonnx

import (
	"testing"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
)

// https://stackoverflow.com/questions/37674306/what-is-the-difference-between-same-and-valid-padding-in-tf-nn-max-pool-of-t
func TestWindowAutoPad(t *testing.T) {
	for _, tc := range []struct {
		autoPad    string
		begin, end []int
	}{
		{"SAME_UPPER", []int{0, 0}, []int{0, 1}},
		{"SAME_LOWER", []int{0, 1}, []int{0, 0}},
		{"VALID", []int{0, 0}, []int{0, 0}},
	} {
		w := window{autoPad: tc.autoPad, kernel: []int{2, 2}, stride: []int{2, 2}}
		require.NoError(t, w.resolve([]int{2, 3}))
		assert.Equal(t, tc.begin, w.begin, tc.autoPad)
		assert.Equal(t, tc.end, w.end, tc.autoPad)
	}
}
