# Security Policy

## Supported versions

Only the latest release receives fixes.

## Reporting a vulnerability

Please **do not** open a public issue. Use
[GitHub private vulnerability reporting](https://github.com/karthikkay07/llamapilot/security/advisories/new).
You should get a response within a week.

## Scope notes

llamapilot runs the `llama-cli` binary you configure, passing prompts as arguments.
It never uses a shell, so prompts cannot inject commands. Treat your
`llamapilot.toml` as trusted input, because it chooses which binary is executed.
