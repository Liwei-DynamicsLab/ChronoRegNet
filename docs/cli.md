# Command reference

The installed entry point is `chronoregnet`; `python -m chronoregnet` selects the same interface. Each subcommand provides its own argument help.

| Command | Purpose |
| --- | --- |
| `chronoregnet phase train` | Fit the registered ClockVAE array workflow |
| `chronoregnet phase infer` | Export phase and circular latent diagnostics |
| `chronoregnet pool` | Aggregate raw RNA counts over circular neighborhoods |
| `chronoregnet skeleton build` | Construct registered candidate support |
| `chronoregnet skeleton preflight` | Check the candidate-construction configuration and resources |
| `chronoregnet prepare observation` | Prepare the blockwise network observation matrix |
| `chronoregnet prepare metadata` | Prepare aligned network metadata |
| `chronoregnet grn check` | Validate network inputs and their identity |
| `chronoregnet grn fit` | Fit the continuous network model |
| `chronoregnet grn export` | Export named regulatory edges |
| `chronoregnet grn bootstrap` | Run the registered bootstrap workflow where its source-pool contract is applicable |
| `chronoregnet grn recover` | Prepare interruption diagnostics and checkpoint recovery |
| `chronoregnet plot history` | Plot training and validation losses with their source record |
| `chronoregnet plot phase` | Plot paired phases and wrapped errors without recalibration |
| `chronoregnet run` | Execute a recorded sequence of commands from a JSON configuration |

The installed help is authoritative for flags. A help command checks interface availability; scientific fitting additionally requires a valid input set and the selected workflow configuration. See [input formats](input_formats.md) and [tutorials](tutorials/README.md).

Use `chronoregnet phase train --rna-only` for the RNA-only array workflow. `phase infer` recognizes RNA-only checkpoints; its `--rna-only` option explicitly selects RNA alone when applying a paired checkpoint. These options do not relax the existing time-metadata or candidate-network requirements. See the [RNA-only walkthrough](tutorials/phase_inference.md#run-without-atac).

For an existing workflow configuration:

```sh
chronoregnet run --config path/to/workflow.json --check-only
chronoregnet run --config path/to/workflow.json
```

Replace `path/to/workflow.json` with the workflow you prepared. `--check-only` validates its structure; it does not run the steps or verify their scientific inputs. Paths inside the configuration are relative to its directory. Each step records its command, elapsed time, exit code and expected output hashes. The runner rejects an existing control directory or pre-existing expected outputs; choose a new output location for a new run.
