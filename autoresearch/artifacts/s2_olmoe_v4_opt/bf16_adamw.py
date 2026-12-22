"""Single-pass gradient clipping and AdamW for the resident BF16 stages."""

import torch
import triton
import triton.language as tl

if __package__:
    from . import grad_codec, kernel_tuning
else:
    import grad_codec
    import kernel_tuning

_UPDATE_CONFIGS = (
    (1024, 4, False),
    (512, 4, True),
    (1024, 4, True),
    (2048, 4, True),
    (2048, 8, True),
    (4096, 8, True),
)

# (block, warps, independent moment ranges). Give each warp its own
# exponent range without reducing the number of threads in a CTA.
_PACKED_CONFIGS = (
    (128, 1, 1), (256, 1, 1), (256, 2, 1), (512, 2, 1), (512, 4, 1), (1024, 4, 1),
    (256, 2, 2), (512, 4, 4), (1024, 8, 8), (512, 2, 2), (1024, 4, 4),
)


def _identity_decay(decay):
    # The smallest relative half-gap toward zero for finite BF16 is
    # 2^-9 at a normal power of two. Leave a factor of two for FP32
    # rounding. Subnormals have larger relative gaps.
    return 1.0 - 2.0**-10 <= decay <= 1.0


@triton.jit
def _round_bf16(x):
    # Each in-place ATen op writes BF16 before the next op reads it.
    return x.to(tl.bfloat16).to(tl.float32)


@triton.jit
def _load_moments(Word, Low, High, Header, idx, BLOCK: tl.constexpr, GROUPS: tl.constexpr):
    if GROUPS == 1:
        tag = tl.load(Header + tl.program_id(0)).to(tl.int32)
    else:
        tag = tl.load(Header + idx // (BLOCK // GROUPS)).to(tl.int32)
    word = tl.load(Word + idx).to(tl.int32)
    lo = tl.load(Low + idx).to(tl.int32)
    # A zero header selects two verbatim BF16 bit patterns. In particular,
    # zero-initialized optimizer buffers require no conversion pass.
    hi = tl.load(High + idx, tag == 0, 0).to(tl.int32)
    vh = tag - 1 + ((word >> 11) & 15)
    me = vh + 64 - ((word >> 7) & 15)
    m = tl.where(tag == 0, word, (word & 0x807f) | (me << 7))
    v = (tl.where(tag == 0, hi, vh) << 8) | lo
    return (m.to(tl.int16).to(tl.bfloat16, bitcast=True).to(tl.float32),
            v.to(tl.int16).to(tl.bfloat16, bitcast=True).to(tl.float32))


@triton.jit
def _store_moments(Word, Low, High, Header, idx, m, v, BLOCK: tl.constexpr, GROUPS: tl.constexpr):
    mb = m.to(tl.bfloat16).to(tl.int16, bitcast=True).to(tl.int32)
    vb = v.to(tl.bfloat16).to(tl.int16, bitcast=True).to(tl.int32)
    vh = (vb >> 8) & 255
    # The high byte of nonnegative v is floor(biased_exponent(v) / 2).
    # Thus vh + 64 predicts the biased exponent of sqrt(v). Store the
    # difference to the actual exponent of m, never an approximate value.
    delta = vh + 64 - ((mb >> 7) & 255)
    checked = tl.where((delta & 15) == delta, vh, 256)
    if GROUPS == 1:
        base = tl.min(vh, 0)
        top = tl.max(checked, 0)
        fits = (top < 128) & (top - base < 16)
        tl.store(High + idx, vh, ~fits)
        tl.store(Header + tl.program_id(0), tl.where(fits, base + 1, 0))
    else:
        width: tl.constexpr = BLOCK // GROUPS
        low = tl.min(tl.reshape(vh, (GROUPS, width)), 1)
        high = tl.max(tl.reshape(checked, (GROUPS, width)), 1)
        keep = (high < 128) & (high - low < 16)
        group = tl.program_id(0) * GROUPS + tl.arange(0, GROUPS)
        pos = group[:, None] * width + tl.arange(0, width)[None, :]
        tl.store(High + pos, tl.reshape(vh, (GROUPS, width)), ~keep[:, None])
        tl.store(Header + group, tl.where(keep, low + 1, 0))
        base = tl.reshape(tl.broadcast_to(low[:, None], GROUPS, width), (BLOCK,))
        fits = tl.reshape(tl.broadcast_to(keep[:, None], GROUPS, width), (BLOCK,))
    # Keep both mantissas and the sign of m. The two nibbles replace the
    # exponent of m. If even one value doesn't fit, use all four bytes.
    packed = (mb & 0x807f) | (delta << 7) | ((vh - base) << 11)
    tl.store(Word + idx, tl.where(fits, packed, mb))
    tl.store(Low + idx, vb)


@triton.jit
def _weight_bits(x, BLOCK: tl.constexpr):
    # Build one little-endian word for each four adjacent BF16 weights.
    # A scalar mask on each BF16 would split this into four store instructions.
    bits = x.to(tl.uint16, bitcast=True).to(tl.uint32)
    lo, hi = tl.split(tl.reshape(bits, (BLOCK // 2, 2)))
    pair = lo | (hi << 16)
    a, b = tl.split(tl.reshape(pair, (BLOCK // 4, 2)))
    return a.to(tl.uint64) | (b.to(tl.uint64) << 32)


@triton.jit
def _adamw(P, G, M, V, Clip, n, decay, neg_step, inv_bias_sqrt,
           MIX1: tl.constexpr, BETA2: tl.constexpr, EPS: tl.constexpr,
           BLOCK: tl.constexpr, FULL: tl.constexpr, Header=None, Seen=None,
           SKIP_CLEAN: tl.constexpr = False, GradTags=None,
           IDENTITY_DECAY: tl.constexpr = False, GROUPS: tl.constexpr = 1,
           PAIRED_GRAD: tl.constexpr = False):
    idx = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    valid = True if FULL else idx < n
    if Seen is not None:
        tl.static_assert(FULL and BLOCK == 2048)
        # Only rows with no gradient in the entire history have identically
        # zero moments. Apply their decoupled decay with the usual rounding.
        if tl.load(Seen + tl.program_id(0)) == 0:
            if not IDENTITY_DECAY:
                old = tl.load(P + idx).to(tl.float32)
                new = _round_bf16(old * decay)
                tl.store(P + idx, new, new != old)
            return
    original = tl.load(P + idx, valid, 0.)
    p = original.to(tl.float32)
    if GradTags is None:
        g = tl.load(G + idx, valid, 0.).to(tl.float32)
    else:
        tl.static_assert(FULL)
        g = grad_codec.load_grad(G, GradTags, n, BLOCK, PAIRED_GRAD).to(tl.float32)
    if Header is None:
        m = tl.load(M + idx, valid, 0.).to(tl.float32)
        v = tl.load(V + idx, valid, 0.).to(tl.float32)
    else:
        tl.static_assert(FULL)
        m, v = _load_moments(M, V, V + n, Header, idx, BLOCK, GROUPS)
    g = _round_bf16(g * tl.load(Clip).to(tl.float32))

    # Match CUDA lerp_, then mul_ followed by addcmul_ for the second moment.
    if not IDENTITY_DECAY:
        p = _round_bf16(p * decay)
    m = _round_bf16(tl.fma(g - m, MIX1, m))
    v = _round_bf16(tl.fma(g * g, 1.0 - BETA2, _round_bf16(v * BETA2)))
    if Header is None:
        tl.store(M + idx, m, valid)
        tl.store(V + idx, v, valid)
    else:
        _store_moments(M, V, V + n, Header, idx, m, v, BLOCK, GROUPS)

    # sqrt, scalar division, and add_ each materialize a separate BF16
    # result in eager AdamW. CUDA addcdiv_ divides before the final FMA.
    root = _round_bf16(tl.sqrt_rn(v))
    denom = _round_bf16(_round_bf16(root * inv_bias_sqrt) + EPS)
    updated = tl.fma(tl.div_rn(m, denom), neg_step, p)
    if SKIP_CLEAN:
        # A single predicate per vector preserves coalesced stores. Compare
        # the final rounded bits (including signed zeros) after updating both
        # moments, so a skipped write is always an exact no-op.
        tl.static_assert(FULL and BLOCK % 4 == 0)
        old = _weight_bits(original, BLOCK)
        new = _weight_bits(updated.to(tl.bfloat16), BLOCK)
        vec = tl.program_id(0) * (BLOCK // 4) + tl.arange(0, BLOCK // 4)
        tl.store(P.to(tl.pointer_type(tl.uint64)) + vec, new, old != new)
    else:
        tl.store(P + idx, updated, valid)


@triton.jit
def _unpack(Word, Bytes, Header, M, V, n, BLOCK: tl.constexpr, GROUPS: tl.constexpr):
    idx = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    m, v = _load_moments(Word, Bytes, Bytes + n, Header, idx, BLOCK, GROUPS)
    tl.store(M + idx, m)
    tl.store(V + idx, v)


def _check_packing(grad, clip, scalars, block, warps, groups, skip_clean=False):
    """Exercise both layouts and transitions before enabling a plan."""
    g = grad[:16 * block].clone()
    p = torch.zeros_like(g)
    m, v = p.clone(), p.clone()
    word = p.clone().view(torch.int16)
    data = p.clone().view(torch.uint8)
    # Exercise clean, mixed and fully dirty vectors in the same block.
    p.view(-1, 16)[:, 3:10] = 0.125
    p[::16] = -0.0
    ref = p.clone()
    tags = data.new_zeros(16 * groups)
    decoded_m, decoded_v = torch.empty_like(m), torch.empty_like(v)
    rows = g.view(16 * groups, block // groups)
    for i in range(3):
        # Switch the first two ranges in opposite directions. The others
        # cover random gradients of both signs.
        rows[0].fill_(0 if i == 0 else 2.0**-18)
        rows[1].fill_(2.0**-18)
        if i:
            rows[1, 0] = 1.0
        _adamw[(16,)](ref, g, m, v, clip, g.numel(), *scalars, block, True, num_warps=warps)
        _adamw[(16,)](p, g, word, data, clip, g.numel(), *scalars, block, True, tags,
                      SKIP_CLEAN=skip_clean, IDENTITY_DECAY=_identity_decay(scalars[0]),
                      GROUPS=groups, num_warps=warps)
        _unpack[(16,)](word, data, tags, decoded_m, decoded_v, g.numel(), block, groups, num_warps=warps)
        if not (torch.equal(p.view(torch.int16), ref.view(torch.int16))
                and torch.equal(m, decoded_m) and torch.equal(v, decoded_v)):
            return False
        if i < 2 and (tags[i] != 0 or tags[1 - i] == 0):
            return False
    return True


class BF16AdamW(torch.optim.Optimizer):
    """All local parameters receive dense gradients at every pipeline step."""

    def __init__(self, params, *, lr, betas, eps, weight_decay):
        super().__init__(params, dict(lr=lr, betas=betas, eps=eps, weight_decay=weight_decay, step=0))
        self._pending = []
        self._large_update = _UPDATE_CONFIGS[0]
        self._packed_update = None
        self._pack_attention = False
        self._skip_below = 0.0
        self._seen = None
        # Allocate persistent state before the variable-size activation graphs.
        for group in self.param_groups:
            for p in group["params"]:
                if not p.is_cuda or p.dtype != torch.bfloat16 or not p.is_contiguous():
                    raise ValueError("BF16AdamW requires contiguous CUDA BF16 parameters")
                self.state[p]["exp_avg"] = torch.zeros_like(p)
                self.state[p]["exp_avg_sq"] = torch.zeros_like(p)

    def track_embedding(self, weight):
        """Register the untied input embedding before its first update."""
        if weight.size(1) == 2048:
            self._seen = weight.new_zeros(weight.size(0), dtype=torch.uint8)
            self.state[weight]["seen"] = self._seen

    def mark_inputs(self, samples):
        if self._seen is None:
            return None
        # One union across all packs. Preserve the original IDs for F.embedding
        # and include unsupervised prompt tokens as well as target tokens.
        tokens = sorted({token for sample in samples for token in sample["input_ids"]})
        rows = torch.tensor(tokens, dtype=torch.long).to(self._seen.device, non_blocking=True)
        self._seen.index_fill_(0, rows, 1)
        return rows

    @torch.no_grad()
    def tune_large_updates(self, expert_grads=()):
        group = self.param_groups[0]
        if group["step"] or self._packed_update is not None:
            raise RuntimeError("Moment storage can only be selected before the first update")
        plans = self._select_layout(group, bool(expert_grads))
        if self._packed_update is not None:
            block, _, groups = self._packed_update
            for p in group["params"]:
                state = self.state[p]
                # The untied output projection streams as much data as an
                # expert bank. The input embedding has its own sparse plan.
                if "seen" in state or p.numel() % block:
                    continue
                large = p.ndim in (2, 3) and p.numel() >= (1 << 26)
                if large or (self._pack_attention and p.shape == (2048, 2048)):
                    # Reinterpret the existing zeroed storage. Reserve enough
                    # for a lossless fallback on every block simultaneously.
                    state["word"] = state.pop("exp_avg").view(torch.int16)
                    state["bytes"] = state.pop("exp_avg_sq").view(torch.uint8)
                    state["header"] = torch.zeros(p.numel() // block * groups, dtype=torch.uint8, device=p.device)

        if plans:
            states = {p.grad: self.state[p] for p in group["params"] if p.ndim == 3}
            for grads in expert_grads:
                codecs = []
                for buf in grads.buffers:
                    choice = plans.get(tuple(buf.shape[1:]))
                    codec = None
                    if choice is not None and "header" in states[buf]:
                        plan, paired = choice
                        tags = buf.new_empty(buf.numel() // 128, dtype=torch.uint8)
                        codec = grad_codec.GradPacking(tags, plan, paired)
                        states[buf]["grad_packing"] = codec
                    codecs.append(codec)
                grads.packing = tuple(codecs)

    def _select_layout(self, group, tune_gradients):
        # Keep trials away from all live parameters, moments and gradients.
        # Each array is larger than L2. Free the scratch before the first pack.
        scratch = group["params"][0].new_full((4, 1 << 26), 0.01)
        p, g, m, v = scratch.unbind()
        clip = p.new_full((), 0.75)
        beta1, beta2 = group["betas"]
        lr = group["lr"]
        scalars = (1 - lr * group["weight_decay"], -lr / (1 - beta1),
                   1 / (1 - beta2)**0.5, 1 - beta1, beta2, group["eps"])
        identity = _identity_decay(scalars[0])

        def launch(block, warps, full):
            _adamw[(p.numel() // block,)](
                p, g, m, v, clip, p.numel(), *scalars, block, full,
                IDENTITY_DECAY=identity, num_warps=warps)

        self._large_update = kernel_tuning.select(_UPDATE_CONFIGS, launch)

        # Benchmark against the tuned dense kernel, with a conservative
        # fraction of verbatim blocks. Keep separate state for each block
        # size because its header describes exactly that many consecutive pairs.
        rng = torch.Generator(device=p.device).manual_seed(0)
        g.normal_(std=2.0**-18, generator=rng)
        g.view(-1, 8192)[:, -1024:].zero_()
        word = torch.empty_like(m, dtype=torch.int16)
        data = torch.empty_like(v).view(torch.uint8)
        best = 0.98
        for block, warps, groups in _PACKED_CONFIGS:
            word.zero_()
            data.zero_()
            tags = data.new_zeros(p.numel() // block * groups)

            def trial(packed):
                if packed:
                    _adamw[(p.numel() // block,)](p, g, word, data, clip, p.numel(), *scalars,
                                                  block, True, tags, IDENTITY_DECAY=identity,
                                                  GROUPS=groups, num_warps=warps)
                else:
                    launch(*self._large_update)

            raw_ms, packed_ms = kernel_tuning.measure(((False,), (True,)), trial)
            ratio = packed_ms / raw_ms
            if ratio < best and _check_packing(g, clip, scalars, block, warps, groups):
                best = ratio
                self._packed_update = (block, warps, groups)

        if self._packed_update is None:
            return
        block, warps, groups = self._packed_update
        launch_opts = dict(GROUPS=groups, IDENTITY_DECAY=identity, num_warps=warps)
        # Stream through four attention projections so timing includes
        # the launch overhead for smaller tensors without reusing hot data.
        width = 2048 ** 2
        tags = data.new_zeros(p.numel() // block * groups)
        word.zero_()
        data.zero_()
        raw_views = list(zip(*(t.split(width)[:4] for t in (p, g, m, v))))
        packed_views = list(zip(p.split(width)[:4], g.split(width)[:4], word.split(width)[:4],
                                data.split(2 * width)[:4], tags.split(width // block * groups)[:4]))

        def attention(packed):
            if packed:
                for param, grad, avg, sq, header in packed_views:
                    _adamw[(width // block,)](param, grad, avg, sq, clip, width, *scalars,
                                              block, True, header, **launch_opts)
            else:
                for args in raw_views:
                    _adamw[(width // 1024,)](*args, clip, width, *scalars, 1024, False,
                                             IDENTITY_DECAY=identity, num_warps=4)

        raw_ms, packed_ms = kernel_tuning.measure(((False,), (True,)), attention)
        self._pack_attention = packed_ms < raw_ms * 0.98

        sample = next((w for w in group["params"] if w.ndim == 3 and w.numel() >= p.numel()), None)
        if sample is None or not _check_packing(g, clip, scalars, block, warps, groups, skip_clean=True):
            return

        # Reuse private scratch and sample the actual weight distribution.
        # With a fixed nonzero gradient the ratio m/sqrt(v) approaches ±1.
        # Measure the crossover between full and predicated vector stores.
        tags.zero_()
        word.zero_()
        data.zero_()

        def stores(skip):
            _adamw[(p.numel() // block,)](p, g, word, data, clip, p.numel(), scalars[0], -scale,
                                          1.0, *scalars[3:], block, True, tags, SKIP_CLEAN=skip,
                                          **launch_opts)

        scale = 0.0
        for _ in range(32):
            stores(False)
        for scale in (1e-6, 2.5e-6, 5e-6, 10e-6):
            p.copy_(sample.view(-1)[:p.numel()])
            full_ms, skip_ms = kernel_tuning.measure(((False,), (True,)), stores)
            if skip_ms >= 0.99 * full_ms:
                break
            self._skip_below = scale

        if tune_gradients and sample.shape[1:] in ((1024, 2048), (2048, 1024)):
            if __package__:
                from .moe_kernels import tune_grad_packing
            else:
                from moe_kernels import tune_grad_packing

            def update(grad_tags, paired, skip=False):
                _adamw[(p.numel() // block,)](p, g, word, data, clip, p.numel(), *scalars,
                                              block, True, tags, SKIP_CLEAN=skip, GradTags=grad_tags,
                                              PAIRED_GRAD=paired, **launch_opts)

            # m and v are spare dense scratch, independent of word and data.
            return tune_grad_packing(g, m, v, block, warps, update, rng)

    def _update(self, p, grad, state, clip, scalars, skip_clean):
        seen = state.get("seen")
        packing = state.get("grad_packing")
        grad_tags = packing.tags if packing is not None and packing.active else None
        if "header" in state:
            block, warps, groups = self._packed_update
            full = True
            m, v, header = state["word"], state["bytes"], state["header"]
        else:
            groups = 1
            block, warps, full = self._large_update if p.numel() >= (1 << 26) else _UPDATE_CONFIGS[0]
            m, v, header = state["exp_avg"], state["exp_avg_sq"], None
            if seen is not None:
                block, warps, full = 2048, 8, True
        _adamw[(triton.cdiv(p.numel(), block),)](
            p, grad, m, v, clip, p.numel(), *scalars, block, full and p.numel() % block == 0,
            header, seen, SKIP_CLEAN=header is not None and skip_clean, GradTags=grad_tags,
            IDENTITY_DECAY=_identity_decay(scalars[0]), GROUPS=groups, num_warps=warps,
            PAIRED_GRAD=grad_tags is not None and packing.paired,
        )
        if grad_tags is not None:
            packing.active = False

    @torch.no_grad()
    def finish_deferred(self):
        for update in self._pending:
            self._update(*update)
        self._pending.clear()

    @torch.no_grad()
    def step(self, *, total_norm, defer=frozenset()):
        if self._pending:
            raise RuntimeError("Previous AdamW updates must finish before reusing gradients")
        # Same BF16 scalar as clip_grads_with_norm_(max_norm=1.0). Consume
        # it on-device without writing a second copy of the clipped gradients.
        clip = torch.clamp(1.0 / (total_norm + 1e-6), max=1.0)
        for group in self.param_groups:
            group["step"] += 1
            step = group["step"]
            beta1, beta2 = group["betas"]
            lr = group["lr"]
            decay = 1 - lr * group["weight_decay"]
            neg_step = -lr / (1 - beta1**step)
            inv_bias_sqrt = 1 / (1 - beta2**step)**0.5
            # Capture this step's coefficients before the LR scheduler advances.
            scalars = (decay, neg_step, inv_bias_sqrt, 1 - beta1, beta2, group["eps"])
            # Estimate the RMS of a bias-corrected EMA of independent unit
            # gradients for launch selection only. Every lane still computes
            # the complete AdamW update with the original coefficients.
            b = beta1**step
            rms = lr * ((1 - beta1) * (1 + b) / ((1 + beta1) * (1 - b)))**0.5
            skip_clean = 0.0 < rms <= self._skip_below
            for p in group["params"]:
                state = self.state[p]
                if p.grad is None or not p.grad.is_contiguous():
                    raise RuntimeError("Missing or non-contiguous pipeline gradient")
                args = (p, p.grad, state, clip, scalars, skip_clean)
                if p in defer:
                    self._pending.append(args)
                else:
                    self._update(*args)
