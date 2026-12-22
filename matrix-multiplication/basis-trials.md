# A shared input basis for real FP32 multiplication

At order 8,192 the fastest cyclic program C2 took 407.54 ms and the fastest standard Strassen program RS2 took 420.55 ms on one Apple M5. C2 won **20 of 24** comparisons and saved **2.93%** in paired GPU time. Moving two horizontal sums to a common input stage gave the best arithmetic count, yet this variant CF took 1.38% longer than C2 in paired rounds.

[Paper, Section 15](../manuscript/balanced-products.pdf) · [All matched comparisons](basis-trials/summary.csv) · [Raw measurements](basis-trials/) · [Metal generator and runner](basis_trials.py) · [Program checker](check_basis_program.py) · [Trial checker](check_basis_trials.py)

## Same device, same round

Each of the eight methods computes the complete product of the same resident inputs. The table gives separate GPU medians, then the median of $100(1-T_{\rm candidate}/T_{\rm reference})$ across products paired in the same round. Dividing separate medians gives a different statistic.

| Method | Leaf side | Arithmetic ops | Median GPU ms | Largest relative error |
|---|---:|---:|---:|---:|
| RS | 512 | 675,761,094,656 | 422.04 | 6.5303e−6 |
| RS2 | 512 | 675,761,094,656 | **420.55** | 6.5303e−6 |
| RSB | 512 | 664,971,247,616 | 424.44 | 6.5296e−6 |
| RG2 | 512 | 663,561,961,472 | 411.79 | 4.6236e−6 |
| Cyclic | 256 | 553,634,758,656 | 413.64 | 2.7662e−5 |
| C2 | 256 | 553,634,758,656 | **407.54** | 2.7662e−5 |
| CB | 256 | 545,435,942,912 | 413.24 | 2.7649e−5 |
| CF | 256 | **544,398,901,248** | 410.41 | 2.7692e−5 |

Savings relative to the named reference. Negative values indicate extra time. The last column counts paired GPU wins out of 24.

| Candidate / reference | Ops saved | GPU saved | Submission to completion saved | Wins |
|---|---:|---:|---:|---:|
| C2 / RS | 18.07% | 2.74% | 2.73% | 20 |
| C2 / RS2 | 18.07% | **2.93%** | 2.76% | 20 |
| C2 / RSB | 16.74% | 3.65% | 3.03% | 22 |
| C2 / RG2 | 16.57% | 1.25% | 0.15% | 13 |
| C2 / Cyclic | 0.00% | 2.09% | 2.05% | 15 |
| CF / RS2 | 19.44% | 2.66% | 1.93% | 15 |
| CB / RSB | 17.98% | 1.48% | 1.24% | 15 |
| RSB / RS2 | 1.60% | −1.12% | −1.11% | 10 |
| CB / C2 | 1.48% | −2.14% | −1.85% | 7 |
| CF / C2 | 1.67% | −1.38% | −1.83% | 8 |

C2 saved 4.95%, 3.24% and 0.96% of GPU time against RS2 on the three inputs. Against RG2 those values were 2.88%, 2.22% and −0.60%. The first input had elevated pressure at 40 of 82 native driver samples. All 62 and 63 driver samples in the other two runs were normal. The ranking by separate medians is descriptive, and the comparison uses just three input pairs. The observed ordering gives no general performance guarantee.

### What changed on each side

* **RS** streams three standard Strassen levels and executes one further level inside a SIMD group. **RS2** asks the compiler to unroll the inner loop twice. **RSB** also forms two horizontal sums while packing each product. These are all standard Strassen variants.
* **RG2** uses the balanced rank-48 order-four tensor inside one Strassen split, with the same final register split and twofold unroll request.
* **Cyclic** is the [seven-shift order-16 schedule](plane-trials.md) with early input packing. **C2** uses the same unroll hint as RS2 and reschedules the cyclic suffix and reconstruction programs. The comparison with Cyclic changes both factors at once.
* **CB** adds horizontal sums when packing the products of C2. **CF** places them before the outer linear maps on the raw inputs. CB and RSB move exactly the same operation to packing. CF takes advantage of a shared prefix in the cyclic program.

The [rescheduling pass](live_maps.py) visits pending output stores in order of fewest additional input loads and compares this with evaluating dependencies in the original store order. It picks the smaller peak number of live names, tries advancing up to eight independent loads and checks the resulting ordering against the original. It rejects any increase above the original peak. These are source-level counts. Physical register pressure and spills are unknown. Both RS/RS2 and Cyclic/C2 returned identical warmup output hashes in their respective pairs. The two basis placements can change rounding.

### Why the transformation works

Take a square of four fragments in row order and write $S(a,b,c,d)=(a,a+b,c+d,d)=(a,u,v,d)$. With $w=a+d$, the seven left forms are $w,v,a,d,u,v-w,u-w$ and the seven right forms are $w,a,u-w,v-w,d,u,v$. Each list needs just three additional linear gates. This is minimal for those seven nonproportional forms from four stored scalars. The same transformation on all blocks commutes with the two outer input maps. Thus an input transform can be evaluated before product expansion.

For $R$ blocks of side $k=2h$, the register calculation repeats the forms across $P=\lceil h/16\rceil$ panels. The original charge was $Rh^2(14h+10P+8)$. The new charge is $Rh^2(14h+6P+8)$ plus $2Rk^2$ for CB or $2n^2$ for CF. Both still pay the entire outer bill. These counts include every initial addition into zero and every shuffle sum, even the half of those sums discarded by lane selection. They assign no cost to shuffling or moving data.

## Holding out an entire input pair

The fastest observed variant can benefit from being selected and scored on the same inputs. For each of the three input pairs, we put all its rounds aside. For each family we selected the variant with the lowest median GPU time over the other two inputs. We then scored that pair of variants on the omitted input, using the same selection for both clocks. Pooling the held-out pairs gives the following median percentage of GPU time saved. Negative values indicate extra time.

| Experiment | Order | Cyclic vs standard Strassen | Cyclic vs all other methods | Combined vs standard Strassen | Combined wins |
|---|---:|---:|---:|---:|---:|
| [Fragment](plane-trials.md) | 4,096 | −14.76% | −13.82% | 2.10% | 11/18 |
| Fragment | 6,144 | −5.48% | −8.08% | 1.48% | 12/18 |
| Fragment | 8,192 | 0.16% | −0.90% | 5.19% | 14/18 |
| Basis | 8,192 | **1.86%** | **−0.37%** | 1.86% | 17/24 |
| [Wide](wide-trials.md) | 9,216 | 3.58% | 1.96% | 3.58% | 14/24 |
| Wide | 10,240 | **7.56%** | **4.85%** | 7.56% | 21/24 |

Each row uses only methods timed together in that experiment. Standard Strassen includes all available ordinary seven-product variants with MPS or register leaves. The broader reference adds the balanced rank-48 tensor and direct MPS when available. The combined candidate instead adds the balanced tensor to the cyclic choices and compares against standard Strassen. For example, the combined choice selected the balanced tensor on every fragment run and a cyclic variant on every basis and wide run.

At 8,192 the two sessions disagree on which method to select. In the basis experiment the choices against standard Strassen were C2/RS, CB/RS2 and C2/RS2, with 3.15%, 0.83% and 0.96% paired savings. The paired savings of the pooled selection were **1.86% on the GPU and 1.69% from submission to completion**. The broader reference selected RG2 in all three folds, wiping out that advantage. At 9,216 and 10,240 each omission selected WR and RS in the comparison with standard Strassen. The wide results use the earlier kernels and retain the earlier [memory pressure caveat](wide-trials.md).

This is a retrospective check. The two training inputs overlap between folds, and method development used the same device. Three input pairs cannot establish independent replication or identify a universal crossover.

[Selection code](held_input.py) · [Every fold, both clocks and source record hashes](held-input.csv)

```sh
python3 -B -S held_input.py | diff -u held-input.csv -
```

## What persists as the matrices grow

The [uniform proof](basis-bounds.json) allows the standard Strassen comparator arbitrary boxes, padding and free linear maps, with each classical contraction at least 256 positions long. Our circuits use the same minimum and pay for the input basis, repeated panels and output maps. Savings over **every** tree in that class are at least 2.03% from 8,192, 6.76% from 9,216 and **10.36% from 10,240**. For every factor of 32 beyond the initial range, the outer tensor uses 14,186 products in place of 16,807. Section 15 bounds the extra cost of combining them. The lower bound on savings reaches **24.27% from 327,680**. This is a circuit theorem. It cannot predict elapsed time or compare against a tree with unrestricted shorter leaves.

The arithmetic count at 10,240 with the basis at the raw inputs is 972,211,093,504. This is 0.61% below six standard levels at 978,210,534,400. That comparator has 160-wide leaves. The [earlier 10,240 timings](wide-trials.md) used the original five input additions and a different comparison group.

The [boundary construction](thin-basis.json) uses dual embeddings and deletes terms on a final pair of positions that vanish in at least one incident map. On top of uniform partial panels with the same input basis, this saves only 0.062%, 0.329% and 0.017% at 8,192, 9,216 and 10,240 respectively. Even though all three beat six standard levels, seven levels use fewer operations. The [earlier 32-position restriction](restricted-width.json) loses even to allowing regular partial panels. Neither of these boundary variants has a GPU timing.

## Measurement and checks

All kernels use resident real FP32 matrices, 32 by 32 register tiles, the same Metal command queue, fast math off, and a common pool of 2,037 MiB at 8,192. Every timed command includes input packing, all products and reconstruction. GPU time uses command-buffer start and end. Wall time runs from command-buffer creation through completion. Both exclude compilation, input staging, external transfers and validation.

One complete warmup output per method and input was checked over all entries against a blocked FP64 product. The limit was relative Frobenius error below 0.0002. The 1,024 ternary fixture also required exact output from all four register controls. Its timings are excluded from the performance claims. The three 8,192 pairs use Gaussian entries. Each has eight rounds, with every method in every position once and each ordered pair of different methods adjacent once. Repeated timings on a single input are dependent. Raw files retain the input seeds and hashes, source and plan hashes, clocks, validation metrics, warmup hashes and memory samples. Temporary full matrices were discarded after validation. Timed repetitions were not checked separately.

Run from this directory with assertions enabled, Python and NumPy.

```sh
python3 -B check_basis_program.py
python3 -B register_basis.py
python3 -B check_basis_trials.py --check-summary
for m in basis_bounds restricted_width thin_basis; do
    python3 -B -S "$m.py" | diff -u "$(echo "$m" | tr _ -).json" -
done
```

The program checks cover all three generated orders, including the untimed 10,240 plans. The CPU trial check reconstructs the matrix input hashes, dispatch plans, shader sources, scalar counts, execution order and summary. Reproducing the floating-point check itself requires a new GPU run. On a compatible Apple Silicon Mac with ample free memory and the Apple developer tools, use a fresh directory and run one job at a time.

```sh
set -e
export VECLIB_MAXIMUM_THREADS=2 OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2
for spec in 1024:176821 8192:176821 8192:516739 8192:883211; do
    n=$(echo "$spec" | cut -d: -f1)
    offset=$(echo "$spec" | cut -d: -f2)
    python3 -B -u basis_trials.py --directory fresh-basis --size "$n" --seed "$((n+offset))"
done
python3 -B check_basis_trials.py --directory fresh-basis
```
