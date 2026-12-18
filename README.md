# Learning Where to Steer: Noise-Space Geometry for Efficient Offline Multi-Objective Optimization with Generative Models

Yuan Lu\*, Esha Singh\*, Yi-An Ma, Yusu Wang<br>
UC San Diego · \*Equal contribution

[Paper](https://arxiv.org/abs/2609.38920) · [PDF](https://arxiv.org/pdf/2609.38920)

In this paper, we ask how much we can improve the samples of a trained flow model by changing only its initial noise. We fit a Recursive Feature Machine (RFM) to learn which noise directions most affect the predicted objectives. For each trade-off, we shift the noise once along these directions and run the original flow sampler. We call this **Active-Subspace Noise Steering (ASNS)**.

See [paretoflow_rfm.py](experiments/paretoflow_rfm.py) for noise steering and [paretoflow_nets.py](experiments/paretoflow_nets.py) for the guidance methods in Section 4.

## Installation

We used Python 3.8.20, PyTorch 2.0.1 and CUDA 11.8 on NVIDIA RTX A6000 GPUs. The commands below assume Linux x86-64 (glibc 2.28 or later) and Conda.

```bash
git clone https://github.com/yuan-lu-bryan/learning-where-to-steer.git
cd learning-where-to-steer

conda env create -f environment.yml
conda activate ctrl-moo

python -m pip install numpy==1.23.2 scipy==1.10.1 Cython==0.29.37
python -m pip install torch==2.0.1 torchvision==0.15.2 torchaudio==2.0.2 \
    --index-url https://download.pytorch.org/whl/cu118
python -m pip install --no-use-pep517 --no-build-isolation scikit-learn==0.21.3
python -m pip install -r requirements.txt

# scikit-learn 0.21.3 still imports pinv2, which SciPy 1.10 no longer provides.
pls="$CONDA_PREFIX/lib/python3.8/site-packages/sklearn/cross_decomposition/pls_.py"
if grep -q pinv2 "$pls"; then
    sed -i.bak 's/pinv2/pinv/g' "$pls"
fi
python -c "from sklearn.cross_decomposition import PLSRegression"
python -m pip check
```

## Data

Download the task folders you need from [Off-MOO-Bench](https://drive.google.com/drive/folders/1vcrumexX2LcUDmeMtZnyRz3TX1M020xc) (`data_fix_250528`) and place them under `experiments/offline_moo/data/`.

For the example below, copy the entire [zdt2](https://drive.google.com/drive/folders/1DYV1B1cD3s6LyVoT-Zh_Jdakr_KvAJgN) folder to `experiments/offline_moo/data/zdt2/`. Check the training split from the repository root.

```bash
PYTHONPATH=experiments/offline_moo python - <<'PY'
import off_moo_bench as ob
task = ob.make("ZDT2-Exact-v0")
print(task.x.shape, task.y.shape)  # (60000, 30) (60000, 2)
PY
```

RE, DTLZ and ZDT need no further setup. For NAS and MORL, see [EvoXBench](#evoxbench) and [MuJoCo](#mujoco) below.

## Training and sampling

To run RFM-AN on ZDT2 with seed 0, train the flow and one predictor per objective, then sample from the trained flow.

```bash
GPUS=0 TASKS=zdt2 SEEDS=0 bash scripts/train_rfm.sh

GPUS=0 TASKS=zdt2 SEEDS=0 METHODS=adaptive_noise \
    RFM_STAGE1_STEERING_MODE=soft_spectral bash scripts/sample_rfm.sh
```

The first sampling run builds the RFM cache. All four methods share the same flow and predictors. To try another method, change `METHODS` and rerun just the sampling command.

| Method | `METHODS` | Guidance after the initial noise shift |
| --- | --- | --- |
| RFM-AN | `adaptive_noise` | None |
| RFM-APG | `adaptive_projected_guidance` | Projects the gradient onto an active subspace learned at an intermediate time |
| RFM-DAMG | `data_adaptive_manifold_guidance` | Projects the filtered gradient onto a local tangent space when one can be estimated |
| RFM-Cone | `cone_projected` | Projects a preference direction onto the common ascent cone |

All four methods use `soft_spectral` in the paper. If you omit `RFM_STAGE1_STEERING_MODE`, AN and APG default to hard steering.

The sampler writes one `*_hv_results.json` file per run to `experiments/results/saved_metrics_enhanced_training_v1/`. On ZDT2, `hypervolume/D(best)` should be about **4.68**.

## Reproducing the main results

For Table 1, we run all 47 tasks with seeds 0–4. The scripts run one job per GPU. Set `GPUS` to the GPU IDs you want to use. To run a subset of the [tasks](scripts/common.sh), set `TASKS` before training and sampling, e.g. `export TASKS="re21 dtlz2 zdt2"`.

```bash
export GPUS="0 1 2 3"
export SEEDS="0 1 2 3 4"
export RUN_TAG=table1
export RFM_CACHE_DIR=experiments/results/rfm_cache_table1

bash scripts/train_rfm.sh
METHODS="adaptive_noise adaptive_projected_guidance data_adaptive_manifold_guidance cone_projected" \
    RFM_STAGE1_STEERING_MODE=soft_spectral bash scripts/sample_rfm.sh
```

Use `DRY_RUN=1` to print the commands without starting any jobs. If you retrain the flow or predictors, choose a new `RFM_CACHE_DIR`. Changing `RUN_TAG` alone does not invalidate the cache.

### Baselines

ParetoFlow+ uses our trained flow and predictors. ParetoFlow and PCD train their own models. The last command runs the 11 DNN baselines with NSGA-II.

```bash
METHODS=paretoflow_plus bash scripts/sample_rfm.sh
bash scripts/run_paretoflow.sh
bash scripts/run_pcd.sh
bash scripts/run_surrogate_baselines.sh
```

The baseline scripts use the same `GPUS`, `TASKS` and `SEEDS`. To reuse existing ParetoFlow or PCD checkpoints, set `ACTION=sample`.

### Evaluation

With `RUN_TAG=table1`, the RFM methods and ParetoFlow+ write samples to `experiments/results/generated_samples_table1/` and metrics to `experiments/results/saved_metrics_table1/`. Other baselines write to `experiments/offline_moo/results/`. Job logs are in `experiments/logs/public_release/`.

For each task and seed, we rank the methods and D(best) by the hypervolume of the full set (`hypervolume/100th`, higher is better). We then average the ranks within each task family and report the mean and standard deviation over the five seeds.

## Additional setup

### EvoXBench

For C-10/MOP and IN-1K/MOP, download [database20220713.zip](https://drive.google.com/file/d/11bQ1paHEWHDnnTPtxs2OyVY_Re-38DiO/view) and [data20240229.zip](https://drive.google.com/file/d/1r0iSCq1gLFs5xnmp1MDiqcqxNcY5q6Hp/view) from [EvoXBench](https://www.evox.group/libs/evoxbench). Save both archives in the repository root.

```bash
nas=experiments/offline_moo/off_moo_bench/problem/mo_nas
unzip -q database20220713.zip -d "$nas"
unzip -q data20240229.zip -d "$nas"
mv "$nas/data20240229/data" "$nas/data"

python -m pip install -r requirements-nas.txt
python experiments/offline_moo/config_evoxbench.py
```

EvoXBench stores absolute paths in `~/.config/evoxbench/config.json`. Rerun the last command if you move the repository.

### MuJoCo

For MO-Hopper and MO-Swimmer, keep `params_shapes.pkl` alongside the NumPy files in each task folder. We use MuJoCo 2.1.0 with `mujoco-py`.

```bash
conda install -y -c conda-forge mesalib=25.0.5 libgl-devel glew glfw \
    xorg-libx11 xorg-libxext xorg-libxrender
mkdir -p "$HOME/.mujoco"
curl -fL https://github.com/google-deepmind/mujoco/releases/download/2.1.0/mujoco210-linux-x86_64.tar.gz \
    -o mujoco210.tar.gz
tar -xzf mujoco210.tar.gz -C "$HOME/.mujoco"
python -m pip install -r requirements-morl.txt
```

Policy evaluation does not require rendering. Set these variables in each shell before running MORL experiments. `MUJOCO_PY_FORCE_CPU` only affects `mujoco-py`, so PyTorch can still use the GPU.

```bash
export MUJOCO_PY_MUJOCO_PATH="$HOME/.mujoco/mujoco210"
export MUJOCO_PY_FORCE_CPU=1
export LD_LIBRARY_PATH="$MUJOCO_PY_MUJOCO_PATH/bin:$CONDA_PREFIX/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
python -c "import mujoco_py"
```

## Citation

```bibtex
@article{lu2026learning,
  title   = {Learning Where to Steer: Noise-Space Geometry for Efficient Offline Multi-Objective Optimization with Generative Models},
  author  = {Lu, Yuan and Singh, Esha and Ma, Yi-An and Wang, Yusu},
  journal = {arXiv preprint arXiv:2609.38920},
  year    = {2026},
  url     = {https://arxiv.org/abs/2609.38920}
}
```

## Acknowledgements

We build on [Off-MOO-Bench](https://github.com/lamda-bbo/offline-moo), [ParetoFlow](https://github.com/mila-iqia/ParetoFlow), and [PCD](https://github.com/jatan12/PCD).
