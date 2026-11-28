# Object-centric architectures enable efficient causal representation learning

Amin Mansouri, Jason Hartford, Yan Zhang, and Yoshua Bengio · ICLR 2024

[Paper](https://proceedings.iclr.cc/paper_files/paper/2024/file/0396ca5a4c628936609aa819bfbca916-Paper-Conference.pdf) · [Project page](https://amin-mansouri.github.io/projects/oc-crl/) · [arXiv](https://arxiv.org/abs/2310.19054) · [Issues](https://github.com/amin-mansouri/OC-CRL/issues)

<img src="docs/unordered-scene.webp" width="125" alt="Four objects, including two indistinguishable blue circles."> &nbsp; <img src="docs/object-count-mcc.webp" width="370" alt="Position MCC declines with object count for a non-injective ResNet, but stays near 1 for the slot-based method and the injective ResNet.">

*Figure 1 from the paper. Swapping the identities of the two blue objects leaves the image unchanged. A ResNet trained on scenes with no fixed object order recovers positions less reliably as the object count rises.*

## What this project studies

An image of several objects is compatible with multiple orderings of their latent properties. This breaks the assumption that the image uniquely specifies a flattened latent vector. It also makes it hard to tell which object changed between two images when an encoder can reorder its outputs.

OC-CRL learns a set of object slots using a **SA-MESH** autoencoder. A shared set of projection heads maps every slot to scalar object properties. For a pair of images in which one property of one object changes, a matching loss selects the most plausible before-and-after slot correspondence. Training first learns to reconstruct scenes, then fine-tunes the autoencoder jointly with the property heads.

For an object-wise partition with the conditions in Appendix A, the paper compares **d independent perturbation directions** for a shared encoder with **k × d** for an injective ordered encoder with *k* objects and *d* shared properties. These are counts of distinct directions. The empirical sample-size sweep in Figure 7 uses a specific four-object 2D task. There, the slot-based model approaches perfect linear disentanglement with 100 training pairs, and the injective ResNet reaches comparable performance around 10,000 pairs.

On the five-property task with four objects and unknown fully sparse perturbations, the method reports **0.94 ± 0.01 MCC** in 2D (Table 1) and **0.92 ± 0.02** in 3D (Table 3). The reconstruction-only PCA baseline scores 0.84 and 0.78, respectively. The non-injective ResNet scores 0.27 ± 0.01 on this 2D task. The paper evaluates synthetic scenes with two to four objects and simple backgrounds. The 3D benchmark adds occlusion, depth, and lighting. Generalization to natural images is open.

## Reproduction status

This checkout contains the research implementation and experiment recipes. Several compatibility issues need resolving before a clean checkout can run end to end. The commands below distinguish tested configuration and launcher checks from training recipes.

| Area | What the release provides |
| --- | --- |
| Training and evaluation | [Hydra entry points](#experiment-recipes) and historical Slurm scripts. Both entry points reference the old `slot_based_disentanglement` namespace. The tracked package is `src`. Old namespace references also appear in Hydra targets, including the image transforms. |
| Python environment | [The requirements file](requirements.txt) mixes legacy and updated pins, including newer Hydra with older OmegaConf. TorchVision 0.11.1 belongs to the Torch 1.10 generation. The code also uses Lightning 1.x APIs, including `Trainer(gpus=...)`, `LightningLoggerBase`, and `*_epoch_end` hooks, alongside a newer `fit(..., ckpt_path=...)` call. A compatible training environment and API reconciliation are still needed. |
| Datasets and weights | The checkout contains generation code and recipes. The experimental datasets, trained model checkpoints, and Kubruntu image are separate inputs. There is no GitHub Release with these artifacts. |
| Exact paper runs | The checked-in defaults are development defaults. Use the paper’s appendices, the script overrides, and matching datasets and checkpoints to reconstruct an experiment. End-to-end training, Blender rendering, and published scores were not rerun for this README. |

## Installation and a configuration check

Clone the repository and start from its root. The commands below set up a **configuration-only** environment with Python 3.10 and the Hydra generation used by the project.

```bash
git clone https://github.com/amin-mansouri/OC-CRL.git
cd OC-CRL
python3.10 -m venv .venv-config
source .venv-config/bin/activate
python -m pip install 'pip<24.1'
python -m pip install 'hydra-core==1.1.1' 'hydra-colorlog==1.1.0' \
  'hydra-submitit-launcher==1.1.6' 'PyYAML==6.0.2'
python kubric/sparse_clevr_generator.py --help
python - <<'PY'
from hydra import compose, initialize

with initialize(config_path="configs"):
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

For training, use an isolated environment with a compatible Python, Torch, TorchVision, Lightning, and CUDA stack. The paper used a single 40 GB NVIDIA A100 for SA-MESH. The source also imports NumPy, SciPy, scikit-learn, Matplotlib, Pygame, W&B, and the optimization libraries PuLP, CVXPY, and `cvxpylayers`. Some imports are absent from the top-level requirements file. The original commit's [dependency list](https://github.com/amin-mansouri/OC-CRL/blob/bb1fe2b/requirements.txt) is a historical reference. For headless rendering of 2D scenes, SDL may require `SDL_VIDEODRIVER=dummy` and `SDL_AUDIODRIVER=dummy`. The Kubric/Blender tooling uses a separate rendering environment.

## Data and scenes

Both datasets use paired observations. The sample contains images, ground-truth latents, masks, perturbation metadata, and object information such as coordinates and colors. The main experiments change one property of one object per pair. The available property codes are `x`, `y`, `c` (color), `s` (shape), `l` (size), and `p` (rotation). Specify the subset in canonical order and keep its length equal to the latent dimensionality. When testing rotations, choose shapes with a visible change under rotation.

### 2D shapes

The [inertia-balls data module](src/datamodule/inertia_balls_datamodule.py) renders 128 × 128 scenes with Pygame via the [all-properties sparse dataset](src/datamodule/inertia_balls_dataset_all_p_sparse.py). With `datamodule.load_dataset=False datamodule.save_dataset=True`, the data module generates pairs during setup and saves `train_dataset_<properties>_<count>.pt`, `valid_dataset_<properties>_<count>.pt`, and `test_dataset_<properties>_<count>.pt` under `datamodule.data_dir`. To load these files, reverse those two flags. Pass an absolute writable directory and use separate cache paths for different seeds and settings when their filenames would otherwise collide. For seed sweeps, keep each seed’s data and Hydra run directories distinct.

Set `datamodule.sparsity_degree=1`, the object count through `datamodule.n_balls`, and the property set through `datamodule.dataset.properties_list`. Use `datamodule.dataset.injective=False` for interchangeable objects. The ordered ResNet control uses `injective=True` and an `injective_property` outside the targets to give the renderer consistent object identities. For an `x,y` target, color can serve as this identifier.

Appendix F.6 describes 1,000 training pairs per target property and 1,000 pairs each for validation and test. The release’s generation step writes the same data to the validation and test caches. During Lightning setup, the validation loader is then pointed at the training dataset. To reproduce independent validation and test splits, supply a distinct validation cache and update `InertiaBallsDataModule.setup` to preserve it.

### 3D shapes (Sparse CLEVR)

Use the [vendored Kubric tooling](kubric/) and the [experiment worker](kubric/examples/sparse_clevr_worker.py). The worker renders 64 × 64 scenes and writes numbered pair records at `output/<object count>/<subdirectory>/<five-digit ID>.pickle`, alongside image, segmentation, depth, and Blender files. The [Sparse CLEVR loader](src/datamodule/sparse_clevr_dataset.py) reads the pickle records, starting at `datamodule.start_idx.<split>` for up to `datamodule.num_samples.<split>` records. Set `datamodule.data_dir` to the folder that directly contains those files. For raw worker records, set `datamodule.load_dataset=False datamodule.save_dataset=True`. This reads the numbered pickles and writes split-level `.pt` caches in the same directory. To use the caches on later runs, reverse both flags. Check the usable counts because the loader can skip missing or invalid examples.

The checked-in [batch generator](kubric/sparse_clevr_generator.py) launches the worker through Singularity and expects `kubruntu_latest.sif` in the Kubric working directory. The worker hard-codes its output root and default asset manifest under `/home/user/kubric`. Bind the checkout at that path or adapt both paths. The archived worker's list arguments also need repair before the launcher can be used: `argparse` converts the lists before the worker passes them to `ast.literal_eval`. Treat the following as a recipe for the adapted renderer.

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

The commands below adapt the two-object, position-only examples from [run_train_balls.sh](run_train_balls.sh) and [run_train_sparse_clevr.sh](run_train_sparse_clevr.sh). They assume the environment and entry-point issues described above have been reconciled. Substitute absolute paths and run from the repository root in Bash. The original scripts are experiment logs with commented commands, placeholder cluster paths, and W&B login setup.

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
  callbacks=vanilla_slot_attention +model.pl_model_ckpt_path=null \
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

`model.pl_model_ckpt_path` extracts pretrained weights for fine-tuning. Use `ckpt_path=null` for these stages. The archived trainer rewrites a non-null full-state resume checkpoint to clear optimizer and scheduler states. If using that path, work on a copy.

The released model distinguishes a known offset (`known_mechanism=True`), an unknown magnitude with a known changed coordinate (`known_mechanism=False known_action=True`), and a search over candidate coordinates (`known_action=False` with an unknown mechanism). In the signed unknown-magnitude setting, the loss substitutes signed steps of magnitude 0.1. The 2D script rows explore different loss weights. The example above uses the reconstruction-to-latent weighting reported in Appendix F.5. The figure sweep recipes are near the end of the 2D script.

For the 3D variants, switch to `datamodule=sparse_clevr` and use its default dataset group. Set the absolute render path, the raw-record or cache flags described above, and the split indices and sample counts for the generated records. Set `model.encoder.resolution_dim=64 model.encoder.decoder_init_res_dim=4 model.encoder.n_channels=4` for the worker’s RGBA samples and keep the latent dimensions and target lists aligned. The paper reports batch size 128 for 3D and 64 for 2D in SA-MESH pretraining. For the vector baseline see the `inertia_balls_cnn_encoder` rows in the 2D script. The reconstruction-only model implements the random projection, PCA, and supervised linear-regression probes used in the paper.

## Evaluation and outputs

The [evaluation entry point](run_evaluation.py) uses [evaluate_root.yaml](configs/evaluate_root.yaml) and loads the joint model via `Inert.load_from_checkpoint`. The two-object 2D example below uses cached pairs from the matching experiment. Use a checkpoint and holdout produced with the same latent dimensions, property list, object count, and input format.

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

## Citation

```bibtex
@inproceedings{mansouri2024objectcentric,
  title = {Object-centric architectures enable efficient causal representation learning},
  author = {Mansouri, Amin and Hartford, Jason and Zhang, Yan and Bengio, Yoshua},
  booktitle = {International Conference on Learning Representations},
  year = {2024},
  url = {https://arxiv.org/abs/2310.19054}
}
```
