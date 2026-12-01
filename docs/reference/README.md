# Reference

Exact descriptions to look things up in. The code's own `--help` is the authority for
arguments; these pages say what exists and where.

## In this folder

| Page | Describes |
|---|---|
| [Algorithms and implementation credits](implementation.md) | What the project implements, what libraries and data provide, and where to find the source |
| [Command reference](commands.md) | Every command of the three Python tools, one line each |
| [MaleCNS v1.0 data](malecns-v1-data.md) | The connectome release used: files, checksums, licence, where it is stored |
| [Hardware and capacity](hardware-and-capacity.md) | The machine the project ran on and what it can train (inspected 2026-10-22) |

## Elsewhere in the repository

| Subject | Reference |
|---|---|
| Modules of each package | [Architecture](../explanation/architecture.md) (one table per package), [fly-brain modules](../../packages/fly-brain/README.md#modules), [honey-factory layout](../../packages/honey-factory/README.md#layout), [package overview](../../packages/README.md) |
| Dataset contract | [JSON Schemas](../../schemas/honey-factory/README.md) and the [honey-factory specification](../../packages/honey-factory/docs/spec.md) |
| Control protocol (game ↔ agent, one tick per command) | [Control protocol, version 1](../../packages/honey-factory/docs/control-protocol.md) |
| Eye output for honey-factory frames | [fly-vision interface](../../packages/fly-vision/docs/interface.md) |
| Eye parameters and their sources | [fly-vision assumptions register](../../packages/fly-vision/docs/assumptions.md) |
| fly-brain experiment configs | [Config map](../../packages/fly-brain/configs/README.md) |
| Perception metrics | [ADR 0040](../adr/0040-standard-perception-metrics.md) |
| Test suites | [Test guide](../../tests/README.md) |
| Development commands (`just …`) | the [justfile](../../justfile); run `just` to list them |
