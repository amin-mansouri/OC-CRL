#!/usr/bin/env bash
set -euo pipefail

# Run from the repository root in an isolated CUDA-enabled Python 3.11 environment.
mode=${1:?Usage: run-paper-pipeline.sh 2d|3d /absolute/run-directory}
run_dir=${2:?Provide an output directory}
mkdir -p "$run_dir"
run_dir=$(cd "$run_dir" && pwd)
epochs=${OC_CRL_EPOCHS:-1}
batch_size=${OC_CRL_BATCH_SIZE:-4}
train_size=${OC_CRL_TRAIN_PAIRS:-32}
valid_size=${OC_CRL_VALID_PAIRS:-24}
test_size=${OC_CRL_TEST_PAIRS:-24}
python_bin=${OC_CRL_PYTHON:-python}
seed=1234
export SDL_VIDEODRIVER=dummy SDL_AUDIODRIVER=dummy MPLBACKEND=Agg
export WANDB_MODE=offline PYTHONUNBUFFERED=1 HYDRA_FULL_ERROR=1

nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv
"$python_bin" -c 'import torch; assert torch.cuda.is_available(), "A CUDA device is required"; print(torch.__version__, torch.version.cuda, torch.cuda.get_device_name())'
"$python_bin" -m pip check

case "$mode" in
  2d)
    data=(datamodule=inertia_balls datamodule/dataset=all_p_sparse_offset "datamodule.data_dir=$run_dir/data")
    encoder=(model.encoder.resolution_dim=128 model.encoder.decoder_init_res_dim=8 model.encoder.n_channels=3)
    visualization=2D
    ;;
  3d)
    data_dir="$run_dir/rendered/4/xyclp"
    num_pairs=$((train_size + valid_size + test_size))
    for ((i=0; i<num_pairs; i++)); do
      printf -v sample '%05d' "$i"
      test -s "$data_dir/$sample.pickle"
    done
    data=(datamodule=sparse_clevr "datamodule.data_dir=$data_dir"
          datamodule.start_idx.train=0 "datamodule.start_idx.valid=$train_size"
          "datamodule.start_idx.test=$((train_size + valid_size))")
    encoder=(model.encoder.resolution_dim=64 model.encoder.decoder_init_res_dim=4 model.encoder.n_channels=4)
    visualization=clevr
    ;;
  *) printf >&2 'Expected 2d or 3d, received %s\n' "$mode"; exit 2 ;;
esac

data+=(datamodule.n_balls=4 datamodule.sparsity_degree=1 datamodule.dataset.z_dim=5
       'datamodule.dataset.properties_list=[x,y,c,l,p]' "datamodule.batch_size=$batch_size"
       datamodule.num_workers=0 "datamodule.num_samples.train=$train_size"
       "datamodule.num_samples.valid=$valid_size" "datamodule.num_samples.test=$test_size")
runtime=("seed=$seed" print_config=False trainer.accelerator=gpu trainer.devices=1
         +trainer.enable_progress_bar=False trainer.enable_model_summary=False
         trainer.log_every_n_steps=1 trainer.profiler=null '~logger')
training=('model/encoder/slot_attention=mesh' model.encoder.slot_size=64
          model/optimizer=adamw model.optimizer.lr=0.0002
          "trainer.max_epochs=$epochs" trainer.num_sanity_val_steps=0 trainer.val_check_interval=1.0
          '~model/additional_logger' '~callbacks.visualization_callback'
          '~callbacks.learning_rate_monitor' '~callbacks.early_stopping'
          callbacks.model_checkpoint.every_n_train_steps=0 +callbacks.model_checkpoint.every_n_epochs=1
          callbacks.model_checkpoint.save_on_train_epoch_end=True)

"$python_bin" run_training.py "${data[@]}" "${runtime[@]}" "${training[@]}" "${encoder[@]}" \
  model=inertia_balls_slot_attention_ae callbacks=vanilla_slot_attention \
  datamodule.load_dataset=False datamodule.save_dataset=True \
  "hydra.run.dir=$run_dir/pretrain" 2>&1 | tee "$run_dir/pretrain.log"
pretrained="$run_dir/pretrain/checkpoints/last.ckpt"
test -s "$pretrained"

"$python_bin" run_training.py "${data[@]}" "${runtime[@]}" "${training[@]}" "${encoder[@]}" \
  model=inertia_balls_saae_contrastive_recons callbacks=default \
  datamodule.load_dataset=True datamodule.save_dataset=False \
  "model.visualization_method=$visualization" model.z_dim=5 model.disentangle_z_dim=5 \
  model.latent_matching=argmin model.ball_matching=True model.double_matching=False model.use_all_balls_mcc=True \
  model.known_mechanism=False model.known_action=False model.signed_change=True \
  model.pair_recons=True model.w_recons_loss=100.0 model.w_latent_loss=10.0 model.encoder_freeze=False \
  "model.pl_model_ckpt_path=$pretrained" "hydra.run.dir=$run_dir/joint" 2>&1 | tee "$run_dir/joint.log"
checkpoint="$run_dir/joint/checkpoints/last.ckpt"
test -s "$checkpoint"
sha256sum "$checkpoint" > "$run_dir/joint.sha256"

"$python_bin" run_evaluation.py "${data[@]}" "${runtime[@]}" '~callbacks' '~model/additional_logger' \
  model.z_dim=5 datamodule.load_dataset=True datamodule.save_dataset=False \
  "ckpt_path=$checkpoint" "hydra.run.dir=$run_dir/evaluation" 2>&1 | tee "$run_dir/evaluation.log"
grep -q 'Permutation Disentanglement' "$run_dir/evaluation.log"
grep -q 'Linear_Disentanglement' "$run_dir/evaluation.log"
grep -q 'test_reconstruction_loss' "$run_dir/evaluation.log"
sha256sum -c "$run_dir/joint.sha256"
