# AutoPTZ guides

| Goal | Start here |
| --- | --- |
| Set up a computer | [Install](installation.md) and [troubleshoot](troubleshooting.md) |
| Track and frame a subject | [First session](live-cameras.md#first-session) and [motor connection](live-cameras.md#choosing-motor-control) |
| Share one or more shots | [Choose an output](live-cameras.md#sending-video-to-obs) and [install webcams](mac-webcams.md) |
| Add cameras without losing responsiveness | [Measure load](performance.md) and [compare measured runs](research/live-hardware.md) |
| Change defaults | [Configuration](configuration.md) and [advanced flags](flags.md) |
| Contribute | [Architecture](architecture.md), [builds](building.md) and [release checklist](review/next-release.md) |

## Development and releases

See [runtime ownership](architecture.md#where-changes-belong), [framing and control](architecture.md#framing-and-control) and [installer builds](building.md#ci-release). For the current candidate use the [release checklist](review/next-release.md). Previous reviews in `review/` and 2.2 release records in `release/` are historical.

## Reading the research

Use [live measurements](research/live-hardware.md) for observed counts and limits. The [capacity notes](research/live-capacity.md) and [motor audit](research/ptz-control-latency-audit.md) explain tradeoffs. [Virtual PTZ](research/virtual-ptz-simulation.md) and [Mark](research/mark-simulation-fidelity.md) cover simulation limits.

The [pipeline proposal](research/realtime-pipeline-redesign.md) and [tracking redesign](research/streaming-tracking-redesign.md) include experiments. Check [retired features](engineering/retired-experiments.md) before enabling older switches. Dated reviews, release notes and the [archived master plan](review/2026-06-29-master-plan.md) describe earlier snapshots. Use the guides above for current setup.
