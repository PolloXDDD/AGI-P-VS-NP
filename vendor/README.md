# MuJoCo 3.4.0 source

[Native engine](mujoco/src/engine/) · [Headers](mujoco/include/) · [Python bindings](mujoco/python/mujoco/) · [Apache 2.0 license](mujoco/LICENSE)

The version pinned in the Python environment is 3.4.0. The files here come unchanged from [google-deepmind/mujoco at e55fff5](https://github.com/google-deepmind/mujoco/tree/e55fff5dea6f1d5dd7963ca52eecc41d05ad0922), tag `3.4.0`. The source code is copyright 2021 DeepMind Technologies Limited. Box collision code is copyright 2016 Svetoslav Kolev. Original source notices are retained. Upstream states that this is not an officially supported Google product.

This snapshot contains the engine, bindings, headers, native plugins, build files, sample programs and simulator. It excludes the full upstream test suite, example models, notebooks, optional separate ports and documentation media. For the full distribution and build instructions, see [upstream](https://github.com/google-deepmind/mujoco/tree/3.4.0). This repository runs the matching PyPI wheel. Compiling the snapshot is optional and requires external CMake dependencies.

To reproduce the snapshot from a clean upstream checkout, run the following inside that checkout. Replace the destination with an empty directory.

```sh
git archive e55fff5dea6f1d5dd7963ca52eecc41d05ad0922 \
  LICENSE CMakeLists.txt cmake dist include model/CMakeLists.txt plugin python \
  sample simulate src ':(exclude)python/*.ipynb' | tar -xf - -C /path/to/destination
```

For a native library build without the excluded test suite, configure with `-DMUJOCO_BUILD_TESTS=OFF -DMUJOCO_TEST_PYTHON_UTIL=OFF`.
