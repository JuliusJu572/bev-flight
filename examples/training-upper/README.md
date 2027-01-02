# Training surface snapshot · 训练表面快照

Derived from Zürich surveys **©swisstopo** under the [geodata terms](../../DATA.md). Each file stores the training-time upper envelope for a single 1 km² tile. It covers training tiles only. See [per-tile checksums and differences](manifest.json).

The compact view model and range heads were fitted using the highest vertex of **each intersecting triangle**. The current collision archive uses the high point of the part **inside the cell**. Across 19 training tiles, 181,414 of 760,000 upper heights decreased after clipping. No roof class changed. The actual mesh, terrain, images, renderer and weak labels are identical. The earlier upper heights affect measured range, supervision, visibility and which camera poses the sampler accepts.

训练时保留了相交三角形的整体顶高。后续处理先按 5 m 格子裁剪三角形，再计算格内的顶高。19 个训练街区共有 760,000 格，裁剪后 181,414 格的顶高变低，建筑掩码没有变化。该差别会影响采样姿态、遮挡、模拟测距与监督目标。此目录只供复现训练过程。

Use `python tools/training_surface.py` after unpacking the [42-tile input archive](../../DATA.md). Use its separate output directory for rendering the training clips and rebuilding the two heads. Leave the release archive unchanged for all camera evaluations, logged flights and the automatic-collection example. See [experiment commands](../../EXPERIMENTS.md).
