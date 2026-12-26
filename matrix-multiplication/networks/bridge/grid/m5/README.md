# A dense 2,048-square weighted grid on Apple M5

[Eight paired rounds](w16.json) gave a median W16/direct GPU time ratio
of **26.64**. Direct MPS won every round. The [summary](summary.csv)
lists the separate median GPU times of 162.937 ms for W16 and 6.148 ms
for direct MPS. The median paired wall-time ratio was 25.63. A 65.56%
reduction in abstract arithmetic did not translate into a timing win.

The [follow-up comparison](shuffle.md) combines the two joins with the product.
The fused W16 kernel saved 39.00% against the original kernel and returned
the same output hashes. Direct MPS still won all eight rounds.

## What ran

[The runner](measure_w16.py) serializes the same [stream plan](../stream.py)
as the [CUDA single-block trial](../main-1-direct.json). It uses all
31,969,861 points at digit side 16, weight magnitude 3 and leaf side 4.
The 321 slabs preserve the original per-row order, signed indices,
FP32 scales and transposed recovery. Each [Metal leaf](weighted.metal)
computes four-term dot products. W16 costs 5,915,133,392 real operations
including the maps. Direct multiplication costs 17,175,674,880 in the
same arithmetic model.

Both methods consume resident FP32 inputs and write a complete output.
The GPU clock covers a complete command buffer, including every map,
slab and layout conversion. Wall timing includes encoding through
synchronization. The one-time CPU plan and serialization took 7.55 s.
Compilation, uploads, allocation, verification and plan construction
are outside both clocks. The W16 workspace of 1,824,982,224 bytes
includes a 1,038,922,384-byte address and scale table. Metal keeps
the slab buffers separate from the linear-map scratch. CUDA reuses
those buffers. The inputs and output add 50,331,648 bytes per session.

Seeds 20261222 and 20261223 each supply two warm-ups per method and
four timed rounds in reversed pairs. The input hashes and direct output
hashes agree with the [earlier M5 experiment](../../metal/m5.json).
Both hosts use NumPy 2.4.4 FP32 normal draws in the same order. Their
input hashes differ. Within each pair both methods use identical bytes.

The runner requires matching SHA-256 digests on two warm-ups and
a replay, each starting with a NaN-filled result. Every replay entry
is checked against CPU FP64 multiplication. Maximum relative Frobenius
errors were 4.047 × 10⁻⁶ for W16 and 8.115 × 10⁻⁷ for MPS, below the
M5 runner's 3 × 10⁻⁵ limit. CUDA used its own 0.003 threshold.

## Reproduce

Run the first command for an offline standard-library check of the
archived records and CSV. The second rebuilds the full table, plans
and inputs on the measuring host with NumPy. It needs about 1.04 GB
of temporary disk space. Fresh timings require an M5 with the macOS
developer tools and NumPy. Use fresh output names.

~~~sh
python3 -B -S audit_w16.py
python3 -B audit_w16.py --rebuild
python3 -B measure_w16.py --output fresh.json
python3 -B audit_w16.py --report fresh.json --rebuild --write fresh.csv
~~~
