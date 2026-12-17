# NeuralSparse-PyTorch

This repository provides a PyTorch implementation of the Graph Sparsification technique from the paper [Robust Graph Representation Learning via Neural Sparsification](https://openreview.net/forum?id=S1emOTNKvS). The implementation is applied to the OGBN-Proteins dataset.

NOTE: For this implementation, I've sampled edges from immediate neighbors and not 1-hop neighbors due to the needs of the dataset (edge embeddings aren't available for every edge).

## Installation

To install the required dependencies, run:

```bash
pip install -r requirements.txt
```

## Usage

To train the model using graph sparsification (NeuralSparse), execute:

```bash
python main.py --mode sparse
```

To train the model without graph sparsification, execute:

```bash
python main.py --mode normal
```

Use `--seed N` (default 0) to set the random seed. Useful options for `--mode sparse`:

| Flag | Default | Meaning |
|---|---|---|
| `--k` | 3 | Edges kept per node (k-neighbor subgraph) |
| `--temperature` | 0.05 | Gumbel-Softmax temperature; the floor `tau_min` when annealing |
| `--anneal_rate` | 1e-3 | `tau = max(tau_min, exp(-r * step))`, as in the paper; `0` keeps `tau` fixed |
| `--anneal_every` | 100 | Update `tau` every N training steps |
| `--num_samples` | 1 | Number of sparsified subgraphs `l` sampled per training step (loss is averaged) |

## Implementation

- **Sparsification network:** a 2-layer MLP scores every edge `(u, v)` from `[x_u, x_v, e_uv]`; `pi_u` is a softmax over u's neighbourhood.
- **Training:** for each node, k edges are sampled *without replacement* with Gumbel-Softmax. The relaxed samples are used as edge weights in message passing, so the sparsification network is trained end-to-end by the task loss.
- **Inference:** each node deterministically keeps its top-k edges by `pi`, i.e. the graph is sparsified at test time too, using the learned strategy.
- Nodes with at most k neighbours keep all of them.

## Results

Baseline (no sparsification) vs NeuralSparse on ogbn-proteins with the current code.

**Setup:** 2-layer GENConv GNN (hidden size 16), uniformly random node partitions (`RandomNodeLoader`: 100 train / 25 val / 25 test parts), Adam (lr 1e-3), early stopping with patience 10 on validation ROC-AUC, best-validation checkpoint evaluated on test. NeuralSparse: k = 3, `tau` annealed from 1.0 to 0.05, l = 1.

**Metric:** the official OGB metric (`ogb.nodeproppred.Evaluator`), i.e. per-task ROC-AUC over the whole split, averaged over the 112 tasks.

**Hardware:** RTX 5070 Ti Laptop GPU, 24 CPU threads, WSL2, torch 2.15.0, torch_geometric 2.8.1.

All values are **mean ± standard deviation over 5 seeds** (`--seed 0` to `4`). The two models were run one after the other, never at the same time.

**TABLE I**: System parameters while training
| **Sparsification** <br> **Method** | **CPU** <br> **Usage (%)** | **GPU** <br> **Usage (%)** | **GPU** <br> **Power (W)** | **RAM** <br> **(MB)** | **vRAM** <br> **(MB)** |
|:----------------------------------:|:--------------------------:|:--------------------------:|:--------------------------:|:---------------------:|:----------------------:|
| None         | 41.0 ± 0.7 | 2.7 ± 0.3 | 11.3 ± 0.1 | 6240 ± 34 | 3890 ± 1 |
| NeuralSparse | 40.4 ± 0.5 | 2.5 ± 0.2 | 10.7 ± 0.1 | 6452 ± 30 | **1151 ± 1** |

**TABLE II**: Training results
| **Sparsification** <br> **Method** | **Parameters** | **Time per** <br> **Epoch (s)** | **Number of** <br> **Epochs** | **Val ROC** <br> **AUC (%)** | **Test ROC** <br> **AUC (%)** | **EDP (W min²)** |
|:----------------------------------:|:--------------:|:-------------------------------:|:-----------------------------:|:----------------------------:|:-----------------------------:|:----------------:|
| None         | 4,592 | 18.5 ± 0.8 | 48.6 ± 12.4 | 78.03 ± 0.39 | 72.93 ± 0.83 | 2707 ± 1569 |
| NeuralSparse | 5,009 | 18.8 ± 0.5 | 45.6 ± 11.0 | **78.83 ± 0.21** | **74.27 ± 0.55** | **2318 ± 1205** |

**TABLE III**: Test ROC-AUC (%) per seed
| **Seed** | **None** | **NeuralSparse** | **Difference** |
|:--------:|:--------:|:----------------:|:--------------:|
| 0 | 71.84 | 74.96 | +3.12 |
| 1 | 73.99 | 74.45 | +0.46 |
| 2 | 72.46 | 74.23 | +1.77 |
| 3 | 72.97 | 73.44 | +0.47 |
| 4 | 73.37 | 74.27 | +0.90 |
| **Mean** | 72.93 | 74.27 | **+1.34 ± 1.13** |

**How these were measured**

- Usage, power and memory were sampled every second, from the first training epoch to the end of the test evaluation.
- CPU usage is the training process's share of all CPU threads. RAM is its peak resident memory.
- GPU usage, GPU power and vRAM come from `nvidia-smi`; vRAM is the peak.
- Time per epoch is training plus validation.
- EDP = average GPU power × (total training + validation time)². It is computed per run, then averaged. Its large spread comes from the number of epochs before early stopping, which varies a lot between seeds.

**Notes**

- **NeuralSparse beat the baseline on all 5 seeds.** The mean gain is +1.34 points of test ROC-AUC (paired t = 2.67, 4 degrees of freedom, two-sided p ≈ 0.06). The gain is consistent but modest, and it varies between seeds (+0.46 to +3.12).
- **Results with the same seed vary slightly between runs.** GPU scatter operations in PyG are non-deterministic.
- **The GPU is mostly idle.** Both models are tiny, so training is bound by building the random subgraphs on the CPU. This is why both take about the same time per epoch.
- **NeuralSparse uses about 70% less GPU memory.** Each node keeps only k = 3 of its edges, so the GNN processes a much smaller graph.
