# System monitor

The header shows live CPU, memory and GPU memory use for the computer running the ModelAnvil API, and the panel adds artifact disk space, load average and per-GPU detail. The panel refreshes every 5 seconds and the figures in the header every 15, while the tab is visible.

- Endpoint: `GET /api/v1/system/resources/` (engineer role or higher). Responses are cached on the server for 2 seconds, so several open tabs cost one probe.
- CPU and memory come from `/proc` on Linux and `sysctl`/`vm_stat`/`ps` on macOS. Disk is the volume holding `MODELANVIL_ARTIFACT_ROOT`.
- NVIDIA GPUs are read with `nvidia-smi` and AMD GPUs with `rocm-smi` when those tools are on the API host. Apple silicon reports the shared system memory pool. No tensor framework is imported and no device memory is allocated.
- Values the host cannot show are reported as unknown, never estimated. The readings describe the API host; a remote worker's GPUs are not included.
- Set `MODELANVIL_SYSTEM_MONITOR=0` on a host shared by several organizations. The endpoint then returns 404 and the header hides the monitor.
