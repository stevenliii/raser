# Notes for everyone working on this repo, including coding agents

Before starting, read `docs/next_steps.md` for where each experiment stands and `docs/design_decisions.md` for why things are the way they are. `README.md` covers setup and running on PACE.

Keep these two files current as you work. This applies to every collaborator and every coding agent:

- **`docs/design_decisions.md`:** add a row whenever you make a choice that changes what we run, how we measure it, or what we leave out: date, decision, reason, what it affects.
- **`docs/next_steps.md`:** update your experiment's section when you finish something, submit or cancel a job, or learn something another experiment needs. Update the status table and the "last updated" date.

Other ground rules:

- Never train on the 112 evaluation tasks in `tasks/valid_tasks.json`.
- Run evaluations through `scripts/run_eval.py` or the Slurm jobs, never `swegemma eval`.
- Keep the GPU list, concurrency, budgets and sampling the same across conditions you compare. Evaluation and collection jobs use `--constraint=HX00|A100-80GB|A100-40GB|L40S` on partitions `ice-gpu,coc-gpu` (see `slurm/baseline.sbatch`); LoRA training needs 80 GB: H100/H200 (`ice-gpu`) or A100 80 GB (`coc-gpu`), as in `slurm/train_sft.sbatch`.
- Don't download the full dataset or model weights to a laptop; they live on PACE.
- Don't run heavy work on PACE login nodes; use `sbatch`.
