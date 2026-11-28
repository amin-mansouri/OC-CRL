# Object-centric architectures enable efficient causal representation learning

**Amin Mansouri, Jason Hartford, Yan Zhang, and Yoshua Bengio**

International Conference on Learning Representations (ICLR), 2024

[Paper](https://proceedings.iclr.cc/paper_files/paper/2024/file/0396ca5a4c628936609aa819bfbca916-Paper-Conference.pdf) · [Project page](https://amin-mansouri.github.io/oc-crl-project/)

## Overview

Causal representation learning aims to recover latent variables that explain changes in observations. In an image of several objects, a useful representation should distinguish **which object changed** and **which of its properties changed**. Many identifiability results assume that an image uniquely determines an ordered latent vector. Yet the same scene is rendered from any ordering of its objects. A continuous change in the scene can also force an ordered representation to swap which coordinate block represents which object.

![Object identities cycle under a quarter turn while the rendered image stays the same.](docs/object-identity.png)

*A symmetric scene makes the ambiguity explicit. The image is unchanged after a quarter turn, while the objects have exchanged positions. Figure 2 of the paper.*

We address this ambiguity by representing the scene as a set of object slots. A **SA-MESH** autoencoder decomposes each image, and shared projection heads map each slot to scalar properties. Given two images related by a sparse perturbation, a matching objective identifies the slots most consistent with the change. The model jointly optimizes image reconstruction and property disentanglement.

Sharing the property map also changes the identifiability requirement. Under the object-wise partition and regularity assumptions in Appendix A, an object-centric encoder can identify the *d* shared properties up to permutation and coordinate-wise affine transformations from *d* independent perturbation directions, compared with *k × d* directions for an injective ordered encoder with *k* objects.

## Results

![Position recovery stays near one for the slot-based model as the number of objects increases. The non-injective ResNet declines.](docs/object-count-mcc.png)

*Position recovery on 2D scenes. The ordered ResNet nearly recovers the latent coordinates when the renderer supplies consistent object identities. Its performance declines with interchangeable objects, while the slot-based model remains close to the injective control. Figure 1 of the paper.*

On the four-object task with position, color, size, and rotation as targets, OC-CRL achieves **0.94 ± 0.01 MCC** in 2D and **0.92 ± 0.02 MCC** in 3D. The corresponding reconstruction-only PCA baseline scores 0.84 and 0.78. In a separate four-object 2D sweep, the slot-based model approaches perfect linear disentanglement at 100 training pairs. The injective ResNet reaches comparable performance at roughly 10,000 pairs.

## Experiments

The [experiment guide](docs/experiments.md) covers Hydra configuration, generation of 2D shapes and Sparse CLEVR scenes, reconstruction and joint training, checkpoint evaluation, and run outputs.

| Component | Location |
| --- | --- |
| Training and evaluation | [run_training.py](run_training.py) · [run_evaluation.py](run_evaluation.py) |
| Models and experiment configuration | [src/models](src/models/) · [configs](configs/) |
| 2D and 3D data pipelines | [src/datamodule](src/datamodule/) · [kubric](kubric/) |
| Experiment overrides and sweeps | [run_train_balls.sh](run_train_balls.sh) · [run_train_sparse_clevr.sh](run_train_sparse_clevr.sh) |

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
