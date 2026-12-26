# Apple M5 memory traffic counter probe

On the M5 running macOS 26.4.1 (25E253), Metal advertised one counter
set, `timestamp`, containing only `GPUTimestamp`. Only stage-boundary
sampling was available. **Physical DRAM reads and writes remain
unmeasured for original W16, shuffled W16 and direct MPS.** These
three programs used the same device model and OS build. The probe
cannot attach byte counts to those earlier timings.

[The inventory](counters.mm) enumerates `MTLDevice.counterSets`,
tests all five sampling points and queries `PerformanceStatistics`
on the IOKit service identified by the Metal device's registry ID.
The 11 numeric properties include utilization and memory occupancy.
The only name containing “byte” was `TiledSceneBytes`. Its scope and
units for compute work are unspecified. A device-wide property can
also reflect other work.

[The live check](compute.mm) alternates two 64 MiB buffers, reading
one 32-bit word and writing its XOR with a pass-specific constant for
each thread. Each pass is a separate compute encoder in the same
command buffer. All 16,777,216 output words passed validation in
each trial. All 41 pairs of Metal stage timestamps resolved with
positive durations. GPU times below span the complete command buffer.

| Passes | Logical reads + writes | GPU ms | TiledSceneBytes before | After completion | After validation and 250 ms |
|---:|---:|---:|---:|---:|---:|
| 1 | 128 MiB | 1.061 | 688,128 | 0 | 688,128 |
| 8 | 1,024 MiB | 8.402 | 0 | 0 | 294,912 |
| 32 | 4,096 MiB | 33.606 | 0 | 294,912 | 294,912 |

The immediate reading fell after one pass and stayed zero after eight.
The two longer trials had the same delayed value. This property cannot
serve as a cumulative count of compute traffic in these tests. Logical
bytes follow from the shader, with no allowance for cache hits or
writeback. The measurements establish the limits of the interfaces
tested on this configuration.

## Reproduce

The first command checks the [stored probe](m5.json), source digests,
sampling results, work sizes and the device and OS strings from the
three W16 timing records. It uses only the Python standard library.
The second builds and runs a fresh probe with the macOS command-line
developer tools. Use a new destination. No privileged actions are needed.

~~~sh
python3 -B -S probe.py
python3 -B -S probe.py --run fresh.json
python3 -B -S probe.py --check fresh.json
~~~
