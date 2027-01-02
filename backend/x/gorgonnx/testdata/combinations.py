"""Writes random small ONNX graphs, with the results that onnxruntime has for them.

    uv run --with onnx --with onnxruntime --with numpy combinations.py combinations.tar.gz 400

makes the file that TestCombinations reads. Single operators have tests of their own.
This is about what they do to each other: shared inputs, constants, reused memory,
shapes that other operators calculate.

usage: combinations.py FILE COUNT [FIRST_SEED], with these environment variables:
  KIND     "empty" for tensors without elements (the default has some), "nan" for
           NaN and infinity, "big" for larger tensors
  LIMIT    the most elements of a tensor
  ALLOUT   makes every value an output, to find the operator that is wrong

Graph N has N/model.onnx and N/graph.txt, which describes it. For each set of inputs D
there are N/D/in_I.pb, N/D/out_I.pb and N/D/tol_I.txt, by how much that may differ. Graphs
amplify rounding errors: that is measured by changing inputs and constants a little. Set 1 has other values than
set 0, and set 2 another batch size.
"""
import io, os, sys, tarfile, warnings, multiprocessing as mp
import numpy as np, onnx, onnxruntime as ort
from onnx import helper as H, numpy_helper as NH, TensorProto as TP
warnings.filterwarnings("ignore"); np.seterr(all="ignore"); ort.set_default_logger_severity(4)
F32, F64, I64, I32, B = np.float32, np.float64, np.int64, np.int32, np.bool_

KINDS = [os.environ["KIND"]] if "KIND" in os.environ else [""] * 7 + ["empty"]
KIND = KINDS[0]
LIMIT = int(os.environ.get("LIMIT", 200000 if KIND == "big" else 6000))
def session(model):
    o = ort.SessionOptions(); o.log_severity_level = 4
    o.graph_optimization_level = ort.GraphOptimizationLevel.ORT_DISABLE_ALL
    o.intra_op_num_threads = o.inter_op_num_threads = 1
    return ort.InferenceSession(model.SerializeToString(), o, providers=["CPUExecutionProvider"])

def vi(name, a, shape=True):
    return H.make_tensor_value_info(name, H.np_dtype_to_tensor_dtype(a.dtype), a.shape if shape else None)

class Gen:
    def __init__(s, seed):
        s.r = np.random.default_rng(seed); s.opset = int(s.r.choice([9, 11, 12, 13, 15, 17, 18, 20]))
        s.vals, s.const, s.nodes, s.inits, s.inputs, s.n = {}, set(), [], [], [], 0
        s.used = set()
    def name(s, p):
        s.n += 1; return f"{p}{s.n}"
    def ri(s, a, b): return int(s.r.integers(a, b + 1))
    def p(s, x): return s.r.random() < x
    def pick(s, l): return l[s.ri(0, len(l) - 1)]
    def data(s, shape, dt=F32):
        if dt in (F32, F64):
            k = s.ri(0, 4)
            if k == 0: a = s.r.normal(size=shape)
            elif k == 1: a = s.r.uniform(0.1, 3, shape)
            elif k == 2: a = s.r.integers(-3, 4, shape)
            elif k == 3: a = s.r.normal(size=shape) * s.pick([1e-3, 10, 60])
            else: a = s.r.uniform(-1, 1, shape)
            a = np.array(a, dtype=dt)
            if KIND == "nan" and a.size and s.p(.4):
                for _ in range(s.ri(1, 3)): a[tuple(s.ri(0, d - 1) for d in a.shape)] = s.pick([np.nan, np.inf, -np.inf, -0.])
            return a
        if dt == B: return np.asarray(s.r.random(shape) < .5)
        return np.asarray(s.r.integers(-4, 9, shape), dtype=dt)
    def shape(s, rank=None):
        rank = s.ri(0, 4) if rank is None else rank
        d = [1, 2, 3, 4, 5, 7] if s.p(.7) else [1, 2, 3, 8, 9, 17, 33]
        if KIND == "big": d = [1, 3, 8, 16, 31, 64, 100, 257]
        sh = [s.pick(d) for _ in range(rank)]
        if KIND == "empty" and sh and s.p(.3): sh[s.ri(0, rank - 1)] = 0
        while np.prod(sh, dtype=int) > LIMIT / 2: sh[int(np.argmax(sh))] = 2
        return tuple(sh)
    def init(s, a, as_node=None):
        """a constant: an initializer, or a Constant node"""
        a = np.asarray(a); n = s.name("c")
        if s.p(.25) if as_node is None else as_node:
            s.nodes.append(H.make_node("Constant", [], [n], value=NH.from_array(a, n)))
        else: s.inits.append(NH.from_array(a, n))
        s.vals[n] = a; s.const.add(n); return n
    def input(s, a):
        n = s.name("x"); s.inputs.append(n); s.vals[n] = a; return n
    def have(s, f=lambda a: True, dt=(F32,), any_type=False):
        if dt == (F32,) and any_type and s.p(.12): dt = (s.pick([F64, I64, I32]),) if s.p(.8) else (B,)
        l = [n for n, a in s.vals.items() if a.dtype.type in dt and (a.size or KIND == "empty") and f(a)]
        if not l: return None
        # prefer recent values, so that graphs get deep
        return l[max(0, len(l) - 1 - int(s.r.exponential(2.5)))] if s.p(.75) else s.pick(l)
    def partner(s, a, dt=None, rank0=True):
        """a value that broadcasts with a: an existing one, a constant or an input"""
        dt = dt or a.dtype.type
        def ok(b):
            try: return np.broadcast_shapes(a.shape, b.shape) is not None
            except ValueError: return False
        if s.p(.5):
            n = s.have(ok, (dt,))
            if n: return n
        sh = [d if s.p(.7) else 1 for d in a.shape]
        k = s.ri(0, 5)
        if k == 0: sh = []
        elif k == 1: sh = [1]
        elif k == 2 and sh: sh = sh[s.ri(0, len(sh) - 1):]
        elif k == 3: sh = list(a.shape)
        elif k == 4 and len(sh) < 4: sh = [s.ri(1, 3)] + sh
        b = s.data(tuple(sh), dt)
        return s.init(b) if s.p(.6) else s.input(b)
    def node(s, op, ins, outs=1, domain=None, **attrs):
        names = [s.name("v") for _ in range(outs)]
        nd = H.make_node(op, ins, names, **attrs)
        feed = {i: s.vals[i] for i in dict.fromkeys(ins) if i}
        m = H.make_model(H.make_graph([nd], "g", [vi(i, a) for i, a in feed.items()],
              [onnx.ValueInfoProto(name=o) for o in names]), opset_imports=[H.make_opsetid("", s.opset)], ir_version=8)
        try: res = session(m).run(None, feed)
        except Exception as e: return None
        for a in res:
            a = np.asarray(a)
            if a.size > LIMIT or a.ndim > 5: return None
            if KIND != "nan" and a.dtype.kind == "f" and (not np.isfinite(a).all() or (a.size and np.abs(a).max() > 1e4)): return None
            # one that is 0 in another implementation makes Ceil, Sign or Cast jump
            if op in ("Softmax", "Sigmoid", "Exp") and KIND != "nan" and a.size and np.abs(a).min() < 1e-20: return None
            if a.dtype.kind == "i" and a.size and np.abs(a).max() > 1e6: return None
        s.nodes.append(nd)
        for n, a in zip(names, res): s.vals[n] = np.asarray(a)
        if all(i in s.const for i in ins if i): s.const.update(names)
        s.used.update(ins); return names
    def axis(s, rank): return s.ri(-rank, rank - 1)

    # operators
    def unary(s):
        x = s.have()
        op = s.pick("Abs Neg Ceil Floor Cos Sin Exp Log Sqrt Reciprocal Relu LeakyRelu Sigmoid Tanh Softplus Erf Sign Identity Dropout".split())
        if op in ("Log", "Sqrt") and s.p(.8):
            x = (s.node("Abs", [x]) or [x])[0]
        kw = {"alpha": float(s.pick([.01, .2, 1.5]))} if op == "LeakyRelu" and s.p(.7) else {}
        return s.node(op, [x], **kw)
    def binary(s):
        dt = s.pick([F32] * 6 + [I64, F64, I32]); x = s.have(dt=(dt,))
        if not x: x = s.input(s.data(s.shape(), dt))
        y = s.partner(s.vals[x]); a = [x, y] if s.p(.5) else [y, x]
        return s.node(s.pick("Add Sub Mul Div Add Mul".split()), a)
    def same(s):
        x = s.have(any_type=True); return s.node(s.pick("Add Sub Mul Div".split()), [x, x])
    def minmax(s):
        x = s.have(); l = [x]
        for _ in range(s.pick([0, 1, 1, 1, 2])): l.append(s.partner(s.vals[x]))
        s.r.shuffle(l); return s.node(s.pick(["Min", "Max"]), [str(n) for n in l])
    def compare(s):
        x = s.have(dt=(s.pick([F32, F32, I64]),)) or s.have()
        return s.node(s.pick(["Less", "Greater"]), [x, s.partner(s.vals[x])])
    def logic(s):
        x = s.have(dt=(B,))
        if not x: return s.compare()
        return s.node("Not", [x]) if s.p(.4) else s.node("And", [x, s.partner(s.vals[x])])
    def cast(s):
        x = s.have(dt=(F32, I64, B, I32, F64)); return s.node("Cast", [x], to=s.pick([TP.FLOAT] * 3 + [TP.INT64, TP.BOOL, TP.INT32, TP.DOUBLE]))
    def concat(s):
        x = s.have(lambda a: a.ndim > 0, (s.pick([F32, F32, F32, I64]),))
        if not x: return
        a = s.vals[x]; ax = s.ri(0, a.ndim - 1); l = [x]
        for _ in range(s.ri(0, 3)):
            f = lambda b: b.ndim == a.ndim and all(p == q or i == ax for i, (p, q) in enumerate(zip(a.shape, b.shape)))
            n = s.have(f, (a.dtype.type,)) if s.p(.6) else None
            if not n:
                sh = list(a.shape); sh[ax] = s.ri(1, 4); d = s.data(tuple(sh), a.dtype.type); n = s.init(d) if s.p(.6) else s.input(d)
            l.append(n)
        s.r.shuffle(l); return s.node("Concat", [str(n) for n in l], axis=ax - (a.ndim if s.p(.3) and s.opset >= 11 else 0))
    def split(s):
        x = s.have(lambda a: a.ndim > 0 and max(a.shape) > 1)
        if not x: return
        a = s.vals[x]; ax = s.pick([i for i, d in enumerate(a.shape) if d > 1]); d = a.shape[ax]
        k = s.ri(2, min(4, d)); cut = sorted(s.r.choice(np.arange(1, d), k - 1, replace=False)); sz = [int(v) for v in np.diff([0, *cut, d])]
        if d % k == 0 and s.p(.4): return s.node("Split", [x], k, axis=ax, **({"num_outputs": k} if s.opset >= 18 else {}))
        if s.opset >= 13: return s.node("Split", [x, s.init(np.array(sz, I64))], k, axis=ax)
        return s.node("Split", [x], k, axis=ax, split=sz)
    def slice(s):
        x = s.have(lambda a: a.ndim > 0, (s.pick([F32, F32, F32, I64, B]),))
        if not x: return
        a = s.vals[x]; axes = sorted(int(v) for v in s.r.choice(a.ndim, s.ri(1, a.ndim), replace=False)); st, en, sp = [], [], []
        for i in axes:
            d = a.shape[i]; b = s.ri(0, d - 1); e = s.ri(b + 1, d); step = s.pick([1, 1, 1, 2, 3, -1, -2])
            if step < 0: b, e = e - 1, (b - 1 if b > 0 else -(2 ** 31))
            elif s.p(.2): e = 2 ** 63 - 1
            elif s.p(.3) and e < d: e -= d
            if s.p(.2) and b > 0: b -= d
            st.append(b); en.append(e); sp.append(step)
        if s.opset < 10:
            if min(sp) < 1 or max(sp) > 1: return
            return s.node("Slice", [x], starts=st, ends=en, axes=axes)
        ins = [x, s.init(np.array(st, I64)), s.init(np.array(en, I64)), s.init(np.array(axes, I64))]
        return s.node("Slice", ins + ([s.init(np.array(sp, I64))] if set(sp) != {1} or s.p(.5) else []))
    def gather(s):
        x = s.have(lambda a: a.ndim > 0, (s.pick([F32, F32, F32, I64]),))
        if not x: return
        a = s.vals[x]; ax = s.axis(a.ndim); d = a.shape[ax]; neg = s.opset >= 11
        i = np.asarray(s.r.integers(-d if neg else 0, d, s.pick([(), (1,), (3,), (2, 2), (5,)])), dtype=s.pick([I64, I64, I32]))
        return s.node("Gather", [x, s.init(i) if s.p(.7) else s.input(i)], axis=ax)
    def transpose(s):
        x = s.have(lambda a: a.ndim > 1, (s.pick([F32] * 4 + [I64, B, F64]),))
        if not x: return
        return s.node("Transpose", [x], **({} if s.p(.2) else {"perm": [int(v) for v in s.r.permutation(s.vals[x].ndim)]}))
    def reshape(s):
        x = s.have(dt=(s.pick([F32] * 4 + [I64]),))
        if not x: return
        a = s.vals[x]; n = a.size; sh = []
        while n > 1 and len(sh) < 3:
            f = [d for d in range(2, n + 1) if n % d == 0]; d = s.pick(f); sh.append(d); n //= d
        if n > 1 or not sh: sh.append(n)
        if s.p(.3): sh.insert(s.ri(0, len(sh)), 1)
        if s.p(.4): sh[s.ri(0, len(sh) - 1)] = -1
        elif sh[0] == (a.shape[0] if a.ndim else 0) and s.p(.5): sh[0] = 0
        return s.node("Reshape", [x, s.init(np.array(sh, I64))])
    def squeeze(s):
        x = s.have(lambda a: 1 in a.shape, any_type=True)
        if not x: return s.unsqueeze()
        ax = [i for i, d in enumerate(s.vals[x].shape) if d == 1]; ax = ax[:s.ri(1, len(ax))]
        if s.p(.3) and s.opset >= 11: ax = [i - s.vals[x].ndim for i in ax]
        if s.p(.2): return s.node("Squeeze", [x])
        return s.node("Squeeze", [x, s.init(np.array(ax, I64))]) if s.opset >= 13 else s.node("Squeeze", [x], axes=ax)
    def unsqueeze(s):
        x = s.have(lambda a: a.ndim < 4, any_type=True); r = s.vals[x].ndim; k = s.ri(1, 2)
        ax = sorted(int(v) for v in s.r.choice(r + k, k, replace=False))
        if s.p(.3) and s.opset >= 11: ax = [i - r - k for i in ax]
        return s.node("Unsqueeze", [x, s.init(np.array(ax, I64))]) if s.opset >= 13 else s.node("Unsqueeze", [x], axes=ax)
    def flatten(s):
        x = s.have(any_type=True); r = s.vals[x].ndim; return s.node("Flatten", [x], axis=s.ri(0 if s.opset < 11 else -r, r))
    def expand(s):
        x = s.have(any_type=True); a = s.vals[x]; sh = [s.ri(1, 4) if d == 1 else s.pick([d, 1]) for d in a.shape]
        if len(sh) < 4 and s.p(.4): sh = [s.ri(1, 3)] + sh
        return s.node("Expand", [x, s.init(np.array(sh, I64))])
    def tile(s):
        x = s.have(lambda a: a.ndim > 0, any_type=True)
        if x: return s.node("Tile", [x, s.init(np.array([s.ri(1, 3) for _ in s.vals[x].shape], I64))])
    def shapes(s):
        x = s.have(any_type=True); k = s.ri(0, 3)
        if k == 0: return s.node("Size", [x])
        if k == 1: return s.node("Shape", [x])
        sh = s.node("Shape", [x])
        if k == 2: return s.node("ConstantOfShape", sh, value=H.make_tensor("v", TP.FLOAT, [1], [1.5]))
        y = s.have(lambda a: a.size == s.vals[x].size); return s.node("Reshape", [y, sh[0]])
    def shapemath(s):
        """Shape, Gather, Unsqueeze and Concat to a Reshape, as exporters write it"""
        x = s.have(lambda a: a.ndim > 1, any_type=True)
        if not x: return
        sh = s.node("Shape", [x]); g = s.node("Gather", [sh[0], s.init(np.array(0, I64))], axis=0)
        u = s.node("Unsqueeze", [g[0], s.init(np.array([0], I64))]) if s.opset >= 13 else s.node("Unsqueeze", g, axes=[0])
        c = s.node("Concat", [u[0], s.init(np.array([-1], I64))], axis=0); return s.node("Reshape", [x, c[0]])
    def softmax(s):
        x = s.have(lambda a: a.ndim > 0)
        if not x: return
        r = s.vals[x].ndim; kw = {} if s.p(.2) else {"axis": s.axis(r) if s.opset >= 11 else s.ri(0, r - 1)}
        return s.node("Softmax", [x], **kw)
    def reduce(s):
        x = s.have(); r = s.vals[x].ndim; op = s.pick(["ReduceMean", "ReduceSum", "ReduceMax", "ReduceL1", "ReduceL2", "ReduceSumSquare", "ReduceLogSumExp", "ReduceLogSum"])
        if op == "ReduceLogSum": x = (s.node("Abs", [x]) or [x])[0]
        kw = {"keepdims": s.ri(0, 1)} if s.p(.7) else {}; ins = [x]
        if r and s.p(.8):
            ax = sorted(int(v) for v in s.r.choice(r, s.ri(1, r), replace=False))
            if s.p(.3) and s.opset >= 11: ax = [i - r for i in ax]
            if s.opset >= 18 or (op == "ReduceSum" and s.opset >= 13): ins.append(s.init(np.array(ax, I64)))
            else: kw["axes"] = ax
        elif s.opset >= 18 or (op == "ReduceSum" and s.opset >= 13): kw["noop_with_empty_axes"] = s.ri(0, 1)
        return s.node(op, ins, **kw)
    def matmul(s):
        x = s.have(lambda a: a.ndim > 0, (s.pick([F32] * 5 + [F64]),))
        if not x: return
        a = s.vals[x]; d = a.shape[-1]; f = lambda b: b.ndim > 0 and b.shape[-2 if b.ndim > 1 else 0] == d
        y = s.have(f, (a.dtype.type,)) if s.p(.4) else None
        if not y:
            sh = [d] + ([s.pick([1, 2, 3, 5, 8, 17] + ([33, 64, 130] if KIND == "big" else []))] if s.p(.85) else [])
            if len(sh) == 2 and a.ndim > 2 and s.p(.5): sh = [v if s.p(.7) else 1 for v in a.shape[:-2]] + sh
            b = s.data(tuple(sh), a.dtype.type); y = s.init(b) if s.p(.6) else s.input(b)
        return s.node("MatMul", [x, y])
    def gemm(s):
        x = s.have(lambda a: a.ndim == 2)
        if not x: return s.flatten()
        a = s.vals[x]; ta, tb = s.ri(0, 1), s.ri(0, 1); m, k = a.shape[::-1] if ta else a.shape; n = s.pick([1, 2, 3, 6, 11])
        b = s.data((n, k) if tb else (k, n)); ins = [x, s.init(b) if s.p(.7) else s.input(b)]
        if s.p(.7) or s.opset < 11:
            c = s.data(s.pick([(n,), (1, n), (m, 1), (m, n), (1,), ()])); ins.append(s.init(c) if s.p(.7) else s.input(c))
        kw = {"transA": ta, "transB": tb}
        if s.p(.3): kw["alpha"] = .5
        if s.p(.3): kw["beta"] = 2.
        return s.node("Gemm", ins, **kw)
    def image(s):
        x = s.have(lambda a: a.ndim == 4 and min(a.shape[2:]) >= 2) if s.p(.8) else None
        return x or s.input(s.data((s.ri(1, 2), s.pick([1, 2, 3, 4, 8]), *(s.ri(3, 60 if KIND == "big" else 12) for _ in "hw"))))
    def conv(s):
        x = s.image(); c = s.vals[x].shape[1]; g = s.pick([d for d in range(1, c + 1) if c % d == 0]); o = g * s.ri(1, 4)
        k = [s.pick([1, 1, 2, 3, 3, 5]) for _ in "hw"]
        w = s.data((o, c // g, *k)); ins = [x, s.init(w) if s.p(.9) else s.input(w)]
        if s.p(.6): ins.append(s.init(s.data((o,))))
        kw = {"kernel_shape": k}
        if g > 1 or s.p(.5): kw["group"] = g
        if s.p(.6): kw["pads"] = [s.ri(0, v // 2) for v in k * 2]
        elif s.p(.3): kw["auto_pad"] = s.pick(["SAME_UPPER", "SAME_LOWER", "VALID"])
        if s.p(.4): kw["strides"] = [s.ri(1, 3) for _ in k]
        if s.p(.2): kw["dilations"] = [s.ri(1, 2) for _ in k]
        r = s.node("Conv", ins, **kw)
        if r and s.p(.3): return s.batchnorm(r[0]) or r
        return r
    def batchnorm(s, x=None):
        x = x or s.have(lambda a: a.ndim in (2, 3, 4)) or s.image(); c = s.vals[x].shape[1]
        v = [np.nan_to_num(s.data((c,)), nan=1, posinf=2, neginf=-2) for _ in range(3)] + [ np.asarray(s.r.uniform(.2, 2, (c,)), F32)]
        return s.node("BatchNormalization", [x] + [s.init(a, False) for a in v], **({"epsilon": 1e-3} if s.p(.5) else {}))
    def pool(s):
        x = s.image(); op = s.pick(["MaxPool", "MaxPool", "GlobalAveragePool", "GlobalMaxPool"])
        if op != "MaxPool": return s.node(op, [x])
        k = [s.ri(1, 3) for _ in "hw"]; kw = {"kernel_shape": k}
        if s.p(.7): kw["strides"] = [s.ri(1, 3) for _ in k]
        if s.p(.4): kw["pads"] = [s.ri(0, v - 1) for v in k * 2]
        if s.p(.3) and s.opset >= 10: kw["ceil_mode"] = 1
        pd = kw.get("pads", [0] * 4)
        if any(s.vals[x].shape[2 + i] + pd[i] + pd[i + 2] < k[i] for i in (0, 1)): return
        return s.node(op, [x], **kw)
    def gelu(s):
        x = s.have(); k = F32(1.4142135); q = s.p(.5)
        d = s.node("Div", [x, s.init(k)]); e = d and s.node("Erf", d); a = e and s.node("Add", [e[0], s.init(F32(1))])
        if not a: return
        if q:
            m = s.node("Mul", [x, a[0]]); return m and s.node("Mul", [m[0], s.init(F32(.5))])
        m = s.node("Mul", [x, s.init(F32(.5))]); return m and s.node("Mul", [m[0], a[0]])
    def layernorm(s):
        x = s.have(lambda a: a.ndim > 1 and a.shape[-1] > 1)
        if not x or s.opset >= 18: return
        m = s.node("ReduceMean", [x], axes=[-1]); d = m and s.node("Sub", [x, m[0]]); q = d and s.node("Mul", [d[0], d[0]])
        v = q and s.node("ReduceMean", q, axes=[-1]); e = v and s.node("Add", [v[0], s.init(F32(1e-3))]); r = e and s.node("Sqrt", e)
        return r and s.node("Div", [d[0], r[0]])
    def reverse(s):
        x = s.have(lambda a: a.ndim > 1, any_type=True)
        if not x or s.opset < 10: return
        b = s.ri(0, 1); a = s.vals[x]; l = np.asarray(s.r.integers(1, a.shape[1 - b] + 1, (a.shape[b],)), I64)
        return s.node("ReverseSequence", [x, s.init(l)], batch_axis=b, time_axis=1 - b)

    OPS = [("unary", 7), ("binary", 7), ("same", 1), ("minmax", 2), ("compare", 1), ("logic", 1), ("cast", 1.5), ("concat", 3), ("split", 2), ("slice", 3),
           ("gather", 2), ("transpose", 4), ("reshape", 3), ("squeeze", 1), ("unsqueeze", 1), ("flatten", 1), ("expand", 1.5), ("tile", 1), ("shapes", 1),
           ("shapemath", .7), ("softmax", 2), ("reduce", 3), ("matmul", 3), ("gemm", 2), ("conv", 3), ("batchnorm", 1), ("pool", 2), ("gelu", 1),
           ("layernorm", 1), ("reverse", .5)]
    def build(s):
        for _ in range(s.ri(1, 2)):
            s.input(s.data(s.shape(4) if s.p(.35) else s.shape(s.pick([1, 2, 2, 3, 3, 4, 0]))))
        w = np.array([v for _, v in s.OPS]); w = w / w.sum(); want = s.ri(2, 14)
        for _ in range(60):
            if len([n for n in s.nodes if n.op_type != "Constant"]) >= want: break
            try: getattr(s, s.OPS[int(s.r.choice(len(s.OPS), p=w))][0])()
            except (KeyError, TypeError, ValueError): pass # no value that fits
        # what nothing reads is an output, and now and then something else too
        read = {i for n in s.nodes for i in n.input}; outs = []
        for n in s.nodes:
            if n.op_type == "Constant": continue
            for o in n.output:
                if o not in read or s.p(.08) or os.environ.get("ALLOUT"): outs.append(o)
        # drop what the failed operators left behind
        s.nodes = [n for n in s.nodes if n.op_type != "Constant" or n.output[0] in read]
        s.inits = [i for i in s.inits if i.name in read]
        s.inputs = [i for i in s.inputs if i in read]
        return outs if outs and s.inputs else None

def valid(model, feed):
    """onnxruntime is lenient with the shapes of tensors without elements"""
    m = onnx.ModelProto(); m.CopyFrom(model)
    for i in m.graph.input: i.CopyFrom(vi(i.name, feed[i.name]))
    for o in m.graph.output: o.ClearField("type")
    try: onnx.shape_inference.infer_shapes(m, strict_mode=True, data_prop=True)
    except onnx.shape_inference.InferenceError: return False
    return True

def case(seed):
    global KIND
    KIND = KINDS[seed % len(KINDS)]
    g = Gen(seed); outs = g.build()
    if not outs: return None
    m = H.make_model(H.make_graph(g.nodes, "combinations", [vi(i, g.vals[i]) for i in g.inputs], [vi(o, g.vals[o]) for o in outs], g.inits),
                     opset_imports=[H.make_opsetid("", g.opset)], ir_version=8)
    try: ss = session(m)
    except Exception as e: return ("bad", seed, str(e)[:200])
    files = {"model.onnx": m.SerializeToString(), "graph.txt": (f"opset {g.opset}\n" + "\n".join(
        f"{n.op_type} {[(i, g.vals[i].shape, 'const' if i in g.const else g.vals[i].dtype.name) for i in n.input if i]} -> {[(o, g.vals[o].shape) for o in n.output]} "
        + " ".join(f"{a.name}={H.get_attribute_value(a) if a.type != 4 else '..'}" for a in n.attribute) for n in g.nodes) + f"\noutputs {outs}\n").encode()}
    try: free = session(H.make_model(H.make_graph(g.nodes, "combinations", [vi(i, g.vals[i], False) for i in g.inputs], [onnx.ValueInfoProto(name=o) for o in outs], g.inits), opset_imports=m.opset_import, ir_version=8))
    except Exception: free = None
    def nudge(a):
        return np.asarray(a * (1 + 3e-7 * g.r.choice([-1, 1], a.shape)), a.dtype) if a.dtype.kind == "f" else a
    def nudged(free):
        """the same model with slightly other constants"""
        nodes = [H.make_node("Constant", [], n.output, value=NH.from_array(nudge(g.vals[n.output[0]]), n.output[0])) if n.op_type == "Constant" else n for n in g.nodes]
        return session(H.make_model(H.make_graph(nodes, "combinations", [vi(i, g.vals[i], False) for i in g.inputs], [onnx.ValueInfoProto(name=o) for o in outs],
                       [NH.from_array(nudge(g.vals[i.name]), i.name) for i in g.inits]), opset_imports=m.opset_import, ir_version=8))
    others = [nudged(free) for _ in range(2)] if free else []
    for d in (0, 1, 2):
        feed = {i: g.vals[i] for i in g.inputs}
        if d == 2: # another batch size
            n0 = next((g.vals[i].shape[0] for i in g.inputs if g.vals[i].ndim > 1), None)
            if n0 is None or free is None: break
            feed = {i: np.concatenate([a, a]) if a.ndim > 1 and a.shape[0] == n0 else a for i, a in feed.items()}; ss = free
        if d == 1: # other values, except for indices
            feed = {i: a if a.dtype.kind == "i" else np.asarray(g.r.permutation(a.ravel()).reshape(a.shape) * (F32(.9) if a.dtype.kind == "f" else 1), a.dtype) for i, a in feed.items()}
        try: res = ss.run(None, feed)
        except Exception as e:
            if d == 2: break
            return None
        if not valid(m, feed):
            if d == 2: break
            return None
        tol = [np.zeros(np.shape(a), F64) for a in res]
        for k in range(4):
            pert = {i: nudge(a) for i, a in feed.items()}
            for t, a, b in zip(tol, res, (others[k % 2] if k > 1 and others else ss).run(None, pert)):
                if np.asarray(a).dtype.kind != "f":
                    if not np.array_equal(a, b): return None # depends on rounding
                else: np.maximum(t, np.abs(np.asarray(a, F64) - b), out=t)
        for a in res:
            if np.asarray(a).dtype.kind == "f" and (not np.isfinite(a).all() or (np.size(a) and np.abs(a).max() > 1e6)):
                if d == 0 and KIND != "nan": return None
        for i, n in enumerate(g.inputs): files[f"{d}/in_{i}.pb"] = NH.from_array(feed[n], n).SerializeToString()
        for i, (o, a, t) in enumerate(zip(outs, res, tol)):
            a = np.asarray(a); files[f"{d}/out_{i}.pb"] = NH.from_array(a, o).SerializeToString()
            if a.dtype.kind == "f":
                big = np.abs(a[np.isfinite(a)]).max(initial=0)
                if big > 1e7: return None
                t = 50 * np.nan_to_num(t, nan=0, posinf=0).max(initial=0) + 1e-6 * big + 2e-6
                files[f"{d}/tol_{i}.txt"] = f"{t:.3g}".encode()
    return seed, files

def work(seeds, conn):
    for s in seeds:
        conn.send(("at", s))
        try: r = case(s)
        except Exception as e: r = ("bad", s, "generator: " + repr(e)[:200])
        conn.send(("res", r))
    conn.send(("end", None))

def results(seeds, n):
    """like a pool, but survives onnxruntime crashing the process"""
    from multiprocessing.connection import wait
    ctx = mp.get_context("fork"); todo = {}
    def start(part):
        a, b = ctx.Pipe(False); p = ctx.Process(target=work, args=(part, b), daemon=True); p.start(); b.close(); todo[a] = [p, part, None]
    for k in range(n): start(seeds[k::n])
    while todo:
        for c in wait(list(todo)):
            try: kind, v = c.recv()
            except EOFError:
                p, part, at = todo.pop(c); p.join(); yield ("bad", at, "onnxruntime crashed"); rest = part[part.index(at) + 1:] if at is not None else []
                if rest: start(rest)
                continue
            if kind == "at": todo[c][2] = v
            elif kind == "res": yield v
            else: todo.pop(c)[0].join()

if __name__ == "__main__":
    out, count, first = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]) if len(sys.argv) > 3 else 1
    bad = none = ok = 0; ops = {}
    with tarfile.open(out, "w:gz", compresslevel=1 if count > 1000 else 9) as z:
        for r in results(list(range(first, first + count)), int(os.environ.get("PROCS", mp.cpu_count() - 4))):
            if r is None: none += 1
            elif r[0] == "bad": bad += 1; print(r)
            else:
                ok += 1
                for k, v in r[1].items():
                    f = tarfile.TarInfo(f"{r[0]}/{k}"); f.size = len(v); z.addfile(f, io.BytesIO(v))
                for l in r[1]["graph.txt"].decode().split("\n")[1:-2]: ops[l.split()[0]] = ops.get(l.split()[0], 0) + 1
    print(f"{ok} cases, {none} without a stable result, {bad} that onnxruntime refused"); print(" ".join(f"{k}:{v}" for k, v in sorted(ops.items())))
