# Dual interface validation on SDumont I

Validation used the existing checkout at `/scratch/treinamento/murilo.boratto2/MGXInf` from fresh SSH shells on `sdumont18`. The installer reused vLLM 0.8.5 and the existing local Qwen2.5-0.5B-Instruct checkpoint. It checked package metadata, parsed the tokenizer, checked the local SafeTensors header and embedding dimensions, resolved the default experiment, and ran a synthetic smoke test. The existing model file retained its inode, size and modification time. The second installation also preserved the vLLM package record, generated configuration and 12 existing benchmark reports.

The login shell provided Python 3.6.8 under `python3`. The launcher and `python3 benchmark.py` both started the project's Python 3.10 runtime without manual module or virtual environment activation. They resolved the same engine, local checkpoint, FP16, single GPU, workload, eager mode and 0.8 GPU memory fraction. The automatically allocated port varied as expected. Both managed invocations returned an explicit blocked diagnostic before GPU initialization. [LNCC login-node execution rule](https://github.com/lncc-sered/manual-sdumont/wiki/06-%E2%80%90--Gerenciador-de-filas)

## Measured GPU validation

Slurm job `11785357` ran both interfaces on one Tesla V100-SXM2-32GB on `sdumont8046` using vLLM 0.8.5 and the installed Qwen checkpoint. The job completed in `00:04:26` with exit code `0:0`. Each interface produced eight successful measured requests, 1,024 input tokens and 256 output tokens. The job compared both effective configurations, excluding the allocated ports, and confirmed that both engines reported cumulative-usage token accounting. Both engine logs recorded the legacy NCCL process-group cleanup warning after inference. The measured results, engine logs and Slurm accounting are available in the local workspace under `results/validation/sdumont-11785357/`.

Submit the paired validation from the installed scratch checkout.

```bash
sbatch --parsable --account=treinamento --partition=sequana_gpu_dev \
  --gres=gpu:v100:1 slurm/sdumont/dual-interface.sbatch
```

## Acceptance criteria

| ID | Status | Evidence |
| --- | --- | --- |
| AC42 | PASS | `./mgxinf benchmark` resolved all installed defaults. Synthetic execution and real-inference gating were exercised through the launcher. |
| AC43 | PASS | The explicit advanced command resolved correctly via `python3 benchmark.py`. It accepted all specified parameters. |
| AC44 | PASS | Both source entry points reached the same configuration resolver, execution function and result exporters. |
| AC45 | PASS | The system Python 3.6.8 re-executed the installed Python 3.10 interpreter before package imports. |
| AC46 | PASS | Both entry points ran from SSH login shells without manual module or environment activation. |
| AC47 | PASS | Both resolved `sdumont-v100` automatically. An explicit `--system` also worked. |
| AC48 | PASS | The installer validated and registered the existing Qwen checkpoint. |
| AC49 | PASS | Absolute and relative paths resolved to the same checkpoint. |
| AC50 | PASS | The `qwen-0.5b` alias resolved to the registered checkpoint. |
| AC51 | PASS | CLI concurrency overrode the user configuration. Its precision overrode installed defaults. |
| AC52 | PASS | Effective configuration JSON matched after removing the allocated port. |
| AC53 | PASS | Both interfaces were tested in two fresh SDumont SSH login shells. |
| AC54 | PASS | Slurm job `11785357` produced valid measured artifacts through both interfaces on one V100. |
| AC55 | PASS | The CPU regression suite passed locally and on SDumont, including existing vLLM streaming, workload, metrics and artifact behavior. |

An independent local Git clone passed all 26 CPU tests and a synthetic benchmark. The GitHub repository URL returned HTTP 404 through the public API, and the authenticated account also could not find the repository. The GitHub clone and initial checkpoint download paths remain unverified. Installation was exercised in the existing scratch checkout. Logs from the fresh-shell checks, installer replay and remote regression suite are available in the local workspace under `results/validation/sdumont-renew/`.
