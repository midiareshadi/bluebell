![A bluebell drawn as a genome graph: the stem is a path, and each bell is a loop](assets/header.svg)

# Bluebell

Can the GPU kernel that draws pangenome graphs run much faster if its random reads share cache lines?

A pangenome graph holds many genomes as paths through shared nodes. ODGI draws it by picking random pairs of steps on a path and moving them closer or further apart. Almost every read is random.

**Result:** Bluebell (`group32` in the code) is 3.6x to 4.5x faster than ODGI's own GPU kernel, with no clear loss of drawing quality.

![Seconds for one drawing on the L4 and the T4. Bluebell is 3.8x, 3.6x and 4.5x faster than ODGI.](assets/results.svg)

Averages of 3 random seeds, except "Groups of 8" on the T4 (1 seed).

## The changes

| Kernel | What changes |
|---|---|
| `odgi` | ODGI's own GPU file, compiled unchanged. It checks that `original` is a fair copy. |
| `original` | My copy of ODGI's kernel |
| `original32` | `original` with 32-bit maths. Not my idea: see Credits. |
| `reuse` | One random read removed. ODGI reads a random step only to pick the path, then draws a second step in that path. The first step can be used directly, with the same probabilities. |
| `group` | Lanes work in groups of 8. A group reads 8 neighbouring steps and shares one jump. |
| `group32` | `group` with 32-bit maths |
| `group32r` | `group32` with random numbers kept in registers. Not my idea: see Credits. |

All kernels run with 1,024 threads per block, as ODGI ships.

## Rule, fixed before the first GPU run

On the L4, with one full human chromosome and the same number of updates, **continue only if** a new kernel is at least **1.5x faster** than ODGI's current one, with stress at most **5% higher**. Otherwise stop.

Stress is the layout error: how far drawn distances are from distances along the genomes. Lower is better. It is the measure from the original GPU paper, but I sample close pairs more often and weight them back, because plain sampling was too noisy for a 5% rule. `report.py` applies the rule.

## First result (L4, chr20, one run)

The rule was met. `group` was 2.5x faster with stress +0.9%, and `group32` 3.6x faster with +0.7%. 256 threads per block gave almost the same times, so it is no longer tested.

## Second result (L4, chr20, 3 random seeds, against ODGI's own code)

| Kernel | Speedup | Stress, average |
|---|---|---|
| `odgi` | 1.00x | 0.403 |
| `original` | 1.02x | 0.395 |
| `original32` | 1.04x | 0.393 |
| `reuse` | 1.28x | 0.403 |
| `group` | 2.64x | 0.395 |
| `group32` | 3.81x | 0.397 |
| `group32r` | 3.99x | 0.417 |

- The rule was met by `group` and `group32`.
- `group32r` also met it against `odgi` (+3.4%), but one ODGI run was very noisy (0.424 +/- 0.034). Against `original` it is +5.5%. It is only 4% faster than `group32`, so it is no longer run by default.
- 32-bit maths gives 4% on ODGI's kernel and 44% on top of groups. It helps only when the kernel no longer waits for memory.
- The kernels differ only for pairs closer than 100 DNA letters. Further apart, the errors are almost the same.

## Third result (T4, chr20, against ODGI's own code)

| Kernel | Seeds | Speedup | Stress, average | Change |
|---|---|---|---|---|
| `odgi` | 3 | 1.00x | 0.399 | |
| `original` | 1 | 1.03x | 0.413 | +3.4% |
| `original32` | 3 | 1.10x | 0.416 | +4.0% |
| `reuse` | 1 | 1.02x | 0.428 | +7.3% |
| `group` | 1 | 3.62x | 0.422 | +5.6% |
| `group32` | 3 | 4.53x | 0.407 | +1.9% |

- `group32` met the rule. It is also 4.1x faster than ODGI's kernel with 32-bit maths.
- Kernels with one seed are shown for speed only. One seed is not enough to judge stress: one seed of `original32` gave 0.456, the other two 0.398 and 0.392.
- Almost all of the difference comes from pairs closer than 100 DNA letters. On the L4, that part changes nearly 2x between seeds of ODGI's own kernel.
- `reuse` gives nothing on the T4. I do not know why yet.

## Fourth result (L4, chr6, 3 random seeds, against ODGI's own code)

Chromosome 6 is larger and holds the MHC region, a very variable group of immune genes. The rule and the kernels were fixed before the run.

| Kernel | Speedup | Stress, average | Change |
|---|---|---|---|
| `odgi` | 1.00x | 0.322 | |
| `original32` | 1.01x | 0.317 | -1.6% |
| `group` | 2.78x | 0.315 | -2.0% |
| `group32` | 3.63x | 0.317 | -1.6% |

- `group` and `group32` met the rule.
- 32-bit maths gives 1% on ODGI's kernel and 30% on top of groups.
- The differences in stress are small. I read them as "no clear loss of quality", not as better quality.

## Why is it faster? (L4, chr20, 3 random seeds)

I think the time is saved because lanes share cache lines. I could not read the hardware counters, so I tested this with timings (`bash run.sh why chr20`). In `scattered`, the 8 lanes of a group still share one random start and one jump, but they read steps far apart. The work is the same, and only the shared cache lines are gone.

**Prediction, fixed before the run:** at least 80% of the time saved by groups of 8 disappears when they are scattered.

| Lanes in a group | Seconds | Speedup | Stress | Change |
|---|---|---|---|---|
| 1 | 90.2 | 1.00x | 0.398 | |
| 8, scattered | 88.9 | 1.01x | 0.402 | +1.0% |
| 2 | 56.8 | 1.59x | 0.408 | +2.4% |
| 4 | 38.9 | 2.32x | 0.397 | -0.3% |
| 8 (`group32`) | 31.8 | 2.83x | 0.400 | +0.5% |
| 16 | 27.6 | 3.27x | 0.404 | +1.5% |
| 32 | 24.8 | 3.64x | 0.401 | +0.8% |

Here speedup and change are against groups of 1. **The prediction holds: 98% disappears.**

## Why groups of 8, and not 32?

Groups of 32 (`size32`) are faster, but the drawing gets a little worse. On chr6 (L4, 3 seeds, against `odgi`):

| Kernel | Speedup | Stress, seeds 1, 2, 3 | Change |
|---|---|---|---|
| `group32` | 3.63x | 0.320, 0.315, 0.315 | -1.6% |
| `size32` | 4.75x | 0.323, 0.322, 0.334 | +1.5% |

- `size32` also meets the rule, but its stress is 3.2% above `group32`, and higher in every seed.
- On small genes, in a CPU simulation, stress grows with the group. Against groups of 1, groups of 8 add 1% to 2%, and groups of 32 add 3% to 9%.
- I picked 8 before these tests, and it stays the default. `size32` is a faster choice when a small loss is acceptable.

## Run

    bash run.sh data chr20     # no GPU needed
    bash run.sh build          # no GPU needed
    bash run.sh test           # small genes, seconds to minutes
    bash run.sh chr20          # the real test, on the GPU
    KERNELS="odgi original32 group group32" bash run.sh chr6   # only these kernels
    bash run.sh why chr20      # the test of the explanation above, on the GPU
    bash run.sh draw chr20     # draw the saved layouts again, no GPU needed

## Limits

- The kernels are timed on their own, without ODGI's loading and saving.
- My kernels use device memory. ODGI uses managed memory, so the first iteration of `odgi` also includes moving the data.
- Two of the 24 human chromosome graphs are measured: chr20 on the L4 and the T4, and chr6 on the L4 only.
- Small genes are noisy. Over three genes and two GPUs, the stress of `group32` was between 17% lower and 9% higher than that of `odgi`, so it does not always pass the rule there. `group`, with 64-bit maths, was up to 49% higher on one gene. I do not know why.

## Credits

- 32-bit maths: the first author of the GPU paper did this in his fork, github.com/tonyjie/odgi, commit 3eb211a (November 2025).
- Random numbers in registers: ODGI pull request #599 by Shihab-Shahriar (December 2024). I use my own Philox code.
- Sharing data between lanes: the GPU paper also shuffles loaded nodes inside a warp, and reports 1.5x more speed. That is not active in ODGI's kernel, and I did not compare with it.
- Reading consecutive samples in stochastic gradient descent: batch-Hogwild!, arXiv 1610.05838. There the samples are shuffled first. Mine are not.

## Sources

- ODGI (MIT License): github.com/pangenome/odgi. `original` and `reuse` are adapted from its `src/cuda/layout.cu`.
- "Rapid GPU-Based Pangenome Graph Layout", arXiv 2409.00876.
- PanoBench (IISWC 2025) found that 256 threads per block is faster.
- Data: Human Pangenome Reference Consortium, release 1, PGGB graphs. Not stored in this repo.
