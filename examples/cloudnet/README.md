# Minimal CloudMACE entry points

`initialize.sh` forwards arguments to `scripts/initialize_clouds.py`; `train.sh` forwards them to `scripts/run_train.py`. Use an environment with this checkout and its dependencies available, and run numerical work in a compute allocation.

```bash
bash examples/cloudnet/initialize.sh --help
bash examples/cloudnet/train.sh --config /path/to/fit/config.yaml
```

Supply your own data/configuration and output directory. Research datasets, job scripts, logs and fitted models are kept outside this library's examples.
