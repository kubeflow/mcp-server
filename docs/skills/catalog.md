# Agent Skills catalog

Catalog of independently released Kubeflow skill plugins. Each plugin lives at
`plugins/<plugin>/` with an [Agent Plugins v1.1.0](https://agent-plugins.org/specification) manifest
(`plugin.json`, optional `mcp.json`) and skills under `skills/<skill>/SKILL.md` following the
[Agent Skills specification](https://agentskills.io/specification).

- `plugins/`: plugin packages; skill content is single-sourced here and packaged into the
  `kubeflow-mcp` wheel for MCP serving.
- `.agents/plugins/marketplace.json`: Codex catalog.
- `.claude-plugin/marketplace.json`: Claude Code catalog.

## Plugins

| Plugin | Version | Owner | License | Skills | Requirements |
| --- | --- | --- | --- | --- | --- |
| `kubeflow-training` | 0.1.0 | Kubeflow Authors | Apache-2.0 | `kubeflow-training` | `kubeflow-mcp` server with the Trainer client; Kubeflow Trainer CRD on the cluster |

`plugins/kubeflow-training` includes `mcp.json` (`kubeflow-mcp serve --persona data-scientist`) for
hosts that load Agent Plugins MCP configuration, plus the skill's supporting references. Connect
the server and use a persona that can submit training jobs (`data-scientist` or higher); the
default `readonly` persona can read skill content but cannot run training mutations.

## Install

Register this checkout with either client:

```bash
claude plugin marketplace add .
codex plugin marketplace add .
```

Then install the plugin:

```bash
claude plugin install "kubeflow-training@kubeflow-mcp"
codex plugin add "kubeflow-training@kubeflow-mcp"
```

Once published on the default branch, use `kubeflow/mcp-server` instead of `.`.

Hosts that support MCP Skills do not need the plugin catalog: the `kubeflow-mcp` server serves the
same skill files with the final [SEP-2640 Skills extension](https://github.com/modelcontextprotocol/modelcontextprotocol/blob/main/seps/2640-skills-extension.md)
by advertising `io.modelcontextprotocol/skills` and implementing `skills/list` and `skills/get`.
Skill files are read from the same server via standard `resources/read` at
`skill://<skill-path>/<file-path>` (for example `skill://kubeflow-training/SKILL.md`). There is no
custom `skill://index.json` or alias scheme.

See [contribution guidance](CONTRIBUTING.md) to add a plugin.
