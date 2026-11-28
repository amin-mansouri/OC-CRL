# OC-CRL experiment guide

This guide follows the reconstruction, property-learning, and evaluation stages described in the ICLR paper.

## Hydra configuration

Clone the repository and run from its root. The commands below create an isolated Python 3.11 environment and show how to inspect the Hydra configuration.

```bash
git clone https://github.com/amin-mansouri/OC-CRL.git
cd OC-CRL
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python kubric/sparse_clevr_generator.py --help
python - <<'PY'
from hydra import compose, initialize

with initialize(version_base="1.3", config_path="configs"):
    cfg = compose(config_name="train_root", overrides=[
        "model=inertia_balls_slot_attention_ae",
        "model/encoder/slot_attention=mesh",
        "datamodule=inertia_balls",
        "datamodule.sparsity_degree=1",
        'datamodule.dataset.properties_list=["x","y"]',
        "datamodule.dataset.z_dim=2",
        "datamodule.n_balls=2",
        "ckpt_path=null",
    ])
    print(cfg.model._target_)
    print(cfg.datamodule.dataset.dataset_target)
    print(list(cfg.datamodule.dataset.properties_list))
PY
```

Expected output includes `src.models.inertia_balls_slot_ae_pl.InertiaBallsSlotAttentionAE`, `src.datamodule.inertia_balls_dataset_all_p_sparse.InertialBallAllPropertiesSparseOffset`, and `['x', 'y']`. This checks composition without loading weights or instantiating the data and models.

Use the same environment for training. Set `trainer.accelerator=cpu trainer.devices=1` for CPU runs. The paper used a single 40 GB NVIDIA A100 for SA-MESH. Headless Pygame rendering can use `SDL_VIDEODRIVER=dummy` and `SDL_AUDIODRIVER=dummy`. Kubric and Blender run in a separate rendering environment.

## Data and scenes

Both datasets use paired observations. The sample contains images, ground-truth latents, masks, perturbation metadata, and object information such as coordinates and colors. The main experiments change one property of one object per pair. The available property codes are `x`, `y`, `c` (color), `s` (shape), `l` (size), and `p` (rotation). Specify the subset in canonical order and keep its length equal to the latent dimensionality. When testing rotations, choose shapes with a visible change under rotation.

### 2D shapes

The [inertia-balls data module](../src/datamodule/inertia_balls_datamodule.py) renders 128 × 128 scenes with Pygame via the [all-properties sparse dataset](../src/datamodule/inertia_balls_dataset_all_p_sparse.py). With `datamodule.load_dataset=False datamodule.save_dataset=True`, the data module generates pairs before training and saves `train_dataset_<properties>_<count>.pt`, `valid_dataset_<properties>_<count>.pt`, and `test_dataset_<properties>_<count>.pt` under `datamodule.data_dir`. To load these files, reverse those two flags. Pass an absolute writable directory and use separate cache paths for different seeds and settings when their filenames would otherwise collide. For seed sweeps, keep each seed’s data and Hydra run directories distinct.

Set `datamodule.sparsity_degree=1`, the object count through `datamodule.n_balls`, and the property set through `datamodule.dataset.properties_list`. Use `datamodule.dataset.injective=False` for interchangeable objects. The ordered ResNet control uses `injective=True` and an `injective_property` outside the targets to give the renderer consistent object identities. For an `x,y` target, color can serve as this identifier.

Appendix F.6 describes 1,000 training pairs per target property and 1,000 pairs each for validation and test. The current generator builds distinct training, validation, and test splits. Generate fresh caches in an empty data directory if your existing caches came from the original release, which reused samples across splits.

### 3D shapes (Sparse CLEVR)

Use the [vendored Kubric tooling](../kubric/) and the [experiment worker](../kubric/examples/sparse_clevr_worker.py). The worker renders 64 × 64 scenes and writes numbered pair records at `output/<object count>/<subdirectory>/<five-digit ID>.pickle`, alongside image, segmentation, depth, and Blender files. The [Sparse CLEVR loader](../src/datamodule/sparse_clevr_dataset.py) reads the pickle records, starting at `datamodule.start_idx.<split>` for up to `datamodule.num_samples.<split>` records. Set `datamodule.data_dir` to the folder that directly contains those files. For raw worker records, set `datamodule.load_dataset=False datamodule.save_dataset=True`. This reads the numbered pickles and writes split-level `.pt` caches in the same directory. To use the caches on later runs, reverse both flags. Check the usable counts because the loader can skip missing or invalid examples.

From the repository root, the [paper-config renderer](../scripts/render-paper-sparse-clevr.sh) uses Docker or Apptainer with a pinned Kubruntu image. It renders the four-cube, five-property setting and writes under `4/xyclp/` in the output directory. Pass `OC_CRL_KUBRUNTU_IMAGE=/absolute/path/kubruntu.sif` to reuse an Apptainer image.

```bash
bash scripts/render-paper-sparse-clevr.sh "$PWD/data/sparse-clevr" 3
```

For other property sets, the [batch generator](../kubric/sparse_clevr_generator.py) launches the same worker through Singularity and uses `kubruntu_latest.sif` in the Kubric working directory. The worker defaults to `--job-dir output` and expects its default asset manifest under `/home/user/kubric`. Run from the mounted Kubric checkout at that path, with `output/` writable. Property lists can be passed as a quoted list.

```bash
cd kubric
python sparse_clevr_generator.py \
  --worker_script examples/sparse_clevr_worker.py \
  --num_samples 2 --max_workers 1 --start_id 0 --global_start_id 0 \
  --number_of_objects 2 --subdirectory xy/cube \
  --properties_list "['x','y']" --fixed_properties_list "['c','l','p']" \
  --CLEVR_OBJECTS "['cube']"
```

For a training run, generate enough non-overlapping IDs for each split and record the property subset, allowed shapes, object count, and generation environment. Appendix F.6 describes 20,000 pairs for the 3D dataset. The checked-in Hydra start indices and sizes are examples from other runs. Only load pickle and checkpoint files from trusted sources.

## Experiment recipes

The commands below adapt the two-object, position-only examples from [run_train_balls.sh](../run_train_balls.sh) and [run_train_sparse_clevr.sh](../run_train_sparse_clevr.sh). Use your configured training environment. Substitute absolute paths and run from the repository root in Bash. The overrides below were checked through Hydra composition. The original scripts are experiment logs with commented commands, placeholder cluster paths, and W&B login setup.

### Stage 1 · SA-MESH reconstruction

```bash
export WANDB_MODE=offline
data_dir="$PWD/data/2d-xy"
common=(
  'model/encoder/slot_attention=mesh'
  datamodule=inertia_balls datamodule/dataset=all_p_sparse_offset
  "datamodule.data_dir=$data_dir"
  datamodule.n_balls=2 datamodule.sparsity_degree=1
  'datamodule.dataset.properties_list=["x","y"]' datamodule.dataset.z_dim=2
  datamodule.num_samples.train=2000 datamodule.num_samples.valid=1000
  datamodule.num_samples.test=1000 datamodule.batch_size=64
  model.encoder.resolution_dim=128
  model.encoder.decoder_init_res_dim=8 model.encoder.slot_size=64
  model/optimizer=adamw model.optimizer.lr=0.0002
  '~callbacks.visualization_callback' '~callbacks.early_stopping'
  trainer.max_epochs=2000 ckpt_path=null
)

python run_training.py model=inertia_balls_slot_attention_ae "${common[@]}" \
  callbacks=vanilla_slot_attention model.pl_model_ckpt_path=null \
  'hydra.run.dir=outputs/2d-xy-pretrain'
```

### Stage 2 · Joint reconstruction and property learning

```bash
pretrain_ckpt=/absolute/path/to/reconstruction.ckpt
python run_training.py model=inertia_balls_saae_contrastive_recons "${common[@]}" \
  callbacks=default model.visualization_method=2D \
  model.z_dim=2 model.disentangle_z_dim=2 model.latent_matching=argmin \
  model.ball_matching=True model.double_matching=False model.use_all_balls_mcc=True \
  model.known_action=True model.known_mechanism=False model.signed_change=True \
  model.pair_recons=True model.w_recons_loss=100.0 model.w_latent_loss=10.0 \
  model.encoder_freeze=False "model.pl_model_ckpt_path=$pretrain_ckpt" \
  'hydra.run.dir=outputs/2d-xy-disentangle'
```

`model.pl_model_ckpt_path` extracts pretrained weights for fine-tuning. Use `ckpt_path=null` for these stages. Set the top-level `ckpt_path` to resume a training run with its optimizer and scheduler state.

The released model distinguishes a known offset (`known_mechanism=True`), an unknown magnitude with a known changed coordinate (`known_mechanism=False known_action=True`), and a search over candidate coordinates (`known_action=False` with an unknown mechanism). In the signed unknown-magnitude setting, the loss substitutes signed steps of magnitude 0.1. The 2D script rows explore different loss weights. The example above uses the reconstruction-to-latent weighting reported in Appendix F.5. The figure sweep recipes are near the end of the 2D script.

For the 3D variants, switch to `datamodule=sparse_clevr` and use its default dataset group. Set the absolute render path, the raw-record or cache flags described above, and the split indices and sample counts for the generated records. Set `model.encoder.resolution_dim=64 model.encoder.decoder_init_res_dim=4 model.encoder.n_channels=4` for the worker’s RGBA samples and keep the latent dimensions and target lists aligned. The paper reports batch size 128 for 3D and 64 for 2D in SA-MESH pretraining. For the vector baseline see the `inertia_balls_cnn_encoder` rows in the 2D script. The reconstruction-only model implements the random projection, PCA, and supervised linear-regression probes used in the paper.

### End-to-end CUDA check

From the repository root, run the four-object, five-property configuration with a CUDA-enabled Python 3.11 environment. The runner creates 32 training, 24 validation, and 24 test pairs, trains each stage for one epoch, and verifies standalone evaluation of the joint checkpoint.

```bash
bash scripts/validate-paper-config.sh 2d "$PWD/outputs/check-2d"
bash scripts/validate-paper-config.sh 3d "$PWD/outputs/check-3d"
```

Use a fresh output directory when changing the data or run settings. The 3D check uses Docker or Apptainer for scene generation.

## Evaluation and outputs

The [evaluation entry point](../run_evaluation.py) uses [evaluate_root.yaml](../configs/evaluate_root.yaml) and loads the joint model via `Inert.load_from_checkpoint`. The two-object 2D example below uses cached pairs from the matching experiment. Use a checkpoint and holdout produced with the same latent dimensions, property list, object count, and input format.

```bash
WANDB_MODE=offline python run_evaluation.py \
  ckpt_path=/absolute/path/to/disentanglement.ckpt \
  datamodule=inertia_balls datamodule/dataset=all_p_sparse_offset \
  datamodule.data_dir=/absolute/path/to/data/2d-xy \
  datamodule.n_balls=2 datamodule.sparsity_degree=1 \
  'datamodule.dataset.properties_list=["x","y"]' datamodule.dataset.z_dim=2 \
  datamodule.load_dataset=True datamodule.save_dataset=False model.z_dim=2 \
  '~callbacks.visualization_callback' 'hydra.run.dir=outputs/2d-xy-eval'
```

- **Linear disentanglement (LD)** uses held-out R² from a linear readout. **MCC** aligns inferred and true coordinates by assignment and scores the resulting correlations. These metrics use ground-truth latents for evaluation. The models also log losses and selected segmentation metrics.
- **Training runs** write Hydra configuration and override files under `.hydra/`, plus checkpoints and `best_ckpt_path.txt` for normal checkpointed runs. That text file records the best checkpoint’s basename. With offline W&B, logs remain local.
- **Evaluation runs** call Lightning’s `trainer.test` and create a `testing_output/` directory. Read the trainer and W&B logs for the metrics. The evaluator’s standalone JSON export is commented out. Aggregate seeds and construct comparison tables separately.
