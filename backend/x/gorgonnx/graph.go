package gorgonnx

import (
	"errors"
	"fmt"

	"github.com/owulveryck/onnx-go"
	"gonum.org/v1/gonum/graph"
	"gorgonia.org/gorgonia"
	"gorgonia.org/tensor"
)

// Graph is the top structure that should be compatible with
//    backend.ComputationGraph
// It holds a gorgonia.ExprGraph that is populated on the first call to the
// Run() method
type Graph struct {
	g         *weightedDirectedGraph
	exprgraph *gorgonia.ExprGraph
	m         gorgonia.VM
	vmType    string // the VM kind g.m was compiled as, so a kind change recompiles
	results   []result
	groups    [][]*Node // a reference of all the nodes that belongs to a group
	opset     int64     // default-domain operator set version, 0 if the model did not say
	threads   *threads  // shared with the bodies of loops
	// see SetReuseResults
	reuseResults bool
}

// threads is how many threads an operator may use. Operators keep a pointer to
// that of their graph, so a change needs no new graph.
type threads int

func (t *threads) count() int {
	if t == nil || *t < 1 {
		return 1
	}
	return int(*t)
}

// SetThreads sets how many threads an operator of this graph may use, the one
// that calls Run included. The default is 1. Results do not depend on it.
//
// Conv, MatMul, Gemm, Add, Sub, Mul, Div, Erf, Relu, LeakyRelu, MaxPool,
// GlobalMaxPool and GlobalAveragePool use more than one, if there is enough to do.
// Operators still run one after the other. It must not be called during a run.
func (g *Graph) SetThreads(n int) {
	if g.threads == nil {
		g.threads = new(threads)
	}
	*g.threads = threads(n)
}

// SetReuseResults sets whether a run may write its results to the memory of those of
// the run before, which saves allocating it. Without it, the default, they stay as
// they are. A result can be an input of the next run, which copies it first: set the
// input again after changing what the result holds. It must not be called during a run.
//
// It saves nothing at the moment, as Gorgonia does not support it yet.
func (g *Graph) SetReuseResults(reuse bool) {
	if reuse != g.reuseResults {
		g.closeVM() // it is compiled for one or the other
	}
	g.reuseResults = reuse
}

// opsetBefore reports whether the model declares a default operator set older
// than version. A graph assembled without one follows the current semantics.
func (g *Graph) opsetBefore(version int64) bool {
	return g.opset != 0 && g.opset < version
}

// SetVM used by the backend
// A call to this method do not call the PopulateExprgraph method
// it is the responsibility of the caller to call it before
/*
func (g *Graph) SetVM(vm gorgonia.VM) {
	g.m = vm
}
*/

// GetExprGraph returns the gorgonia graph; if the graph is nil, it populates the graph before returing it
func (g *Graph) GetExprGraph() (*gorgonia.ExprGraph, error) {
	var err error
	if g.exprgraph == nil {
		err = g.PopulateExprgraph()
	}
	return g.exprgraph, err
}

// CheckOpset fulfills the onnx.OpsetChecker interface. It is called once per
// operator set the model imports, before any node is applied, so that a
// domain this backend does not implement is refused at load time instead of
// being dispatched under default-domain semantics.
func (g *Graph) CheckOpset(domain string, version int64) error {
	switch domain {
	case onnx.DefaultOpsetDomain:
		// The default set has always been accepted at any version; an
		// operator this backend lacks is reported when it is reached.
		// The version is kept for operators whose meaning depends on it.
		g.opset = version
		return nil
	case mlDomain:
		if version < mlOpsetMin || version > mlOpsetMax {
			return &onnx.ErrNotImplemented{
				Operator: mlDomain,
				Message: fmt.Sprintf("operator set %s v%d is not supported (supported: v%d to v%d)",
					mlDomain, version, mlOpsetMin, mlOpsetMax),
			}
		}
		return nil
	default:
		return &onnx.ErrNotImplemented{
			Operator: domain,
			Message:  "operator set domain " + domain + " is not supported",
		}
	}
}

// ApplyOperation to fulfill the onnx.Backend interface
func (g *Graph) ApplyOperation(o onnx.Operation, ns ...graph.Node) error {
	nodes := make([]*Node, len(ns))
	for i, n := range ns {
		n.(*Node).operation = &o
		nodes[i] = n.(*Node)
	}
	g.groups = append(g.groups, nodes)
	return nil
}

// Run the graph. It populate the underlying exprgraph if the graph is nil
func (g *Graph) Run() error {
	return g.RunWithVM("tape")
}

// prepare builds the exprgraph and VM the bound inputs require, without
// executing. It reports whether the VM is newly compiled, which a LispMachine
// must not have Reset called on before its first run.
func (g *Graph) prepare(vmType string) (fresh bool, err error) {
	// A new input shape invalidates the built graph: the old shape is baked
	// into every node derived from it. So does a new value of a constant.
	if g.exprgraph != nil && g.inputChanged() {
		g.Reset()
	}

	if g.exprgraph == nil {
		if err := g.PopulateExprgraph(); err != nil {
			return false, err
		}
		// A VM held from before is compiled against nodes that no longer exist.
		g.closeVM()
	}

	// Validate before touching the cached VM: an unknown name must not cost
	// the caller the compiled program it already had.
	switch vmType {
	case "tape", "lisp":
	default:
		return false, errors.New("unknown VM type: " + vmType + " (use 'lisp' or 'tape')")
	}

	// The compiled program depends only on the exprgraph, not on the values
	// bound into it, so it is kept and reused; compiling costs about as much
	// as executing. Everything that discards the exprgraph must therefore
	// also drop the VM.
	if g.m != nil && (g.vmType != vmType || !vmReusable(vmType)) {
		g.closeVM()
	}
	if g.m != nil && g.reuseResults {
		if err := g.copyInputsFromResults(); err != nil {
			return false, err
		}
	}
	if g.m == nil {
		switch vmType {
		case "tape":
			keep := make([]*gorgonia.Node, len(g.results))
			for i, r := range g.results {
				keep[i] = r.from
			}
			// TODO: reuse the memory of results too once Gorgonia can,
			// https://github.com/gorgonia/gorgonia/pull/613.
			g.m = gorgonia.NewTapeMachine(g.exprgraph, gorgonia.WithMemoryReuse(keep...))
		case "lisp":
			g.m = gorgonia.NewLispMachine(g.exprgraph, gorgonia.ExecuteFwdOnly())
		}
		g.vmType = vmType

		return true, nil
	}

	return false, nil
}

// vmReusable reports whether a compiled VM of this kind can be rewound and run
// again.
//
// Only the tape machine can. lispMachine.Reset rewinds the backward pass --
// it sets fwd to the last node, not the first -- while the forward loop runs
// while fwd < len(sorted). A reused LispMachine therefore re-executes only its
// final node and returns the previous run's values for everything else, with
// no error. So lisp gets a fresh VM per run, as it did before VM caching.
func vmReusable(vmType string) bool {
	return vmType == "tape"
}

// RunWithVM runs the graph with the specified VM type ("lisp" or "tape").
// This is primarily for testing to compare VM behaviors.
func (g *Graph) RunWithVM(vmType string) error {
	fresh, err := g.prepare(vmType)
	if err != nil {
		return err
	}
	if !fresh {
		// Rewind the previous run. A just-compiled VM is already rewound.
		g.m.Reset()
	}

	completed := false
	defer func() {
		// What a run that failed or panicked leaves behind is a mix of its results and
		// those of the run before. The next one starts afresh.
		if !completed {
			g.closeVM()
		}
	}()
	if err := g.m.RunAll(); err != nil {
		return err
	}
	completed = true
	if g.reuseResults {
		g.markResultsInInputs()
	}

	// Now sets the output tensor
	for _, r := range g.results {
		root := r.node
		v := r.from.Value()
		if t, ok := v.(tensor.Tensor); ok {
			root.t = t
			continue
		}
		// Some ops (e.g. gorgonia's builtin Lt/Gt on 0-d operands) legitimately
		// return a boxed gorgonia.Scalar rather than a tensor.Tensor when the
		// node's static type is scalar. Wrap it as a 0-d tensor so it can still
		// be surfaced as a root output.
		if s, ok := v.(gorgonia.Scalar); ok {
			root.t = tensor.New(tensor.FromScalar(s.Data()))
			continue
		}
		return errors.New("root node is not a tensor")
	}
	return nil
}

// inputChanged reports whether any leaf carries a tensor the built graph
// can no longer accept. Operation nodes are skipped: their shapes follow from
// their inputs.
func (g *Graph) inputChanged() bool {
	it := g.g.Nodes()
	for it.Next() {
		n := it.Node().(*Node)
		if n.operation == nil && n.outdated() {
			return true
		}
	}

	return false
}

// eachInput calls f for the inputs of the graph that are tensors.
func (g *Graph) eachInput(f func(n *Node, t *tensor.Dense) error) error {
	it := g.g.Nodes()
	for it.Next() {
		n := it.Node().(*Node)
		if t, ok := n.t.(*tensor.Dense); ok && n.operation == nil && !n.constant && n.gorgoniaNode != nil {
			if err := f(n, t); err != nil {
				return err
			}
		}
	}
	return nil
}

// markResultsInInputs finds the results of the last run that are in the memory of an
// input.
func (g *Graph) markResultsInInputs() {
	for i := range g.results {
		g.results[i].inInput = false
	}
	_ = g.eachInput(func(_ *Node, in *tensor.Dense) error {
		for i, r := range g.results {
			if out, ok := r.from.Value().(*tensor.Dense); ok && overlap(in, out) {
				g.results[i].inInput = true
			}
		}
		return nil
	})
}

// copyInputsFromResults gives inputs that are in the memory of a result memory of their
// own, as the next run writes to the former.
func (g *Graph) copyInputsFromResults() error {
	return g.eachInput(func(n *Node, in *tensor.Dense) error {
		for _, r := range g.results {
			out, ok := r.from.Value().(*tensor.Dense)
			if !ok || r.inInput || !overlap(in, out) {
				continue
			}
			t, err := rowMajor(in)
			if err != nil {
				return err
			}
			if err := gorgonia.Let(n.gorgoniaNode, t); err != nil {
				return err
			}
			n.t = t
			return nil
		}
		return nil
	})
}

// overlap reports whether two tensors share memory.
func overlap(a, b *tensor.Dense) bool {
	sizeA, sizeB := a.MemSize(), b.MemSize()
	if sizeA == 0 || sizeB == 0 { // Uintptr panics
		return false
	}
	return a.Uintptr() < b.Uintptr()+sizeB && b.Uintptr() < a.Uintptr()+sizeA
}

// closeVM releases the cached VM, if any. Safe to call when none is held.
func (g *Graph) closeVM() {
	if g.m != nil {
		g.m.Close()
		g.m = nil
		g.vmType = ""
	}
}

// Close releases the compiled VM, which is retained between runs. The graph
// stays usable: the next Run recompiles.
//
// This is not the graph's bulk -- the VM is a few MiB against ~150 MiB of
// intermediates held by the operation nodes. Reset frees those, but measured
// worse: they are reused in place, so returning them only to reallocate them
// churns the heap.
func (g *Graph) Close() {
	g.closeVM()
}

// Reset clears the gorgonia execution graph, allowing the model to be
// rebuilt with different input shapes (e.g., different batch sizes).
// Call this before SetInput when changing batch dimensions.
func (g *Graph) Reset() {
	// Clear all gorgoniaNode references and intermediate tensor values
	it := g.g.Nodes()
	for it.Next() {
		n := it.Node().(*Node)
		n.gorgoniaNode, n.replaced = nil, false
		// Clear tensor values for operation nodes (not inputs/constants)
		// Input tensors will be set again via SetInput before next Run().
		// Drop the provenance flag with the value it describes: the rebuild
		// re-runs the operator, which decides afresh whether its result is a
		// constant, and a flag left over from the previous build could vouch
		// for a tensor this one never produced.
		if n.operation != nil {
			n.t = nil
			n.constant = false
		}
	}
	// Clear the exprgraph - it will be rebuilt on next Run()
	g.exprgraph = nil
	g.closeVM()
}

// PopulateExprgraph creates the underlynig graph by walking the current graph
func (g *Graph) PopulateExprgraph() error {
	built := false
	defer func() {
		// Neither an error nor a panic may leave a part of a graph behind, which the next
		// run would execute.
		if !built {
			g.Reset()
		}
	}()
	g.exprgraph, g.results = gorgonia.NewGraph(), nil
	// Anything nothing else consumes counts as a result, for graphs that were
	// not decoded from a model and so have no marked outputs.
	var results []*Node
	it := g.g.Nodes()
	for it.Next() {
		n := it.Node().(*Node)
		if g.g.To(n.ID()).Len() == 0 || n.output && n.operation != nil {
			results = append(results, n)
		}
	}
	err := g.populateExprgraph(g.findGelus())
	if err == nil {
		err = g.collectResults(results)
	}
	built = err == nil
	return err
}
