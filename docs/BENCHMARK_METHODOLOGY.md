# Benchmark methodology

## Workloads and repetition

MGXInf generates token IDs from a seeded pseudorandom stream. Validate the configured token ID interval against the selected vocabulary. With a minimum length specified, each length is sampled uniformly from its inclusive minimum and maximum. The output length field is a requested maximum. The backend's observed usage records early stops.

A trace is a UTF-8 JSONL file. Each row has a text `prompt` or a list `prompt_token_ids`, plus optional `id` and `max_tokens`. In trace arrival mode, each row also requires a nondecreasing `arrival_offset_s`. Trace inputs use every record. Request exports include identifiers, timings and token counts. The trace itself remains an input artifact.

In closed-loop mode, concurrency limits the number of live requests and a completion allows the next request to enter. The open-loop modes schedule deadlines independently of completions and record admission delay when concurrency is saturated. Uniform arrival uses constant spacing, Poisson arrival uses seeded exponential interarrival times, and bursty arrival emits groups of four requests. Repetitions use the same inputs and arrival schedule.

Warmup requests and server readiness occur before the measured workload. The client records time to readiness and warmup duration independently. vLLM's readiness response naturally combines process startup and model loading. A distinct model load duration requires backend evidence.

## Metrics

| Metric | Definition |
| --- | --- |
| End-to-end latency (ms) | Time from arrival until completion of the response stream. For closed-loop requests, arrival coincides with dispatch. |
| Queue delay (ms) | Time between scheduled arrival and dispatch for open-loop requests. It is zero by definition in closed-loop mode. |
| TTFT (ms) | Time from arrival until receipt of the first token-bearing stream chunk, using token IDs or cumulative usage as evidence. |
| TPOT (ms) | Difference between the last and first token-bearing observation, divided by actual output tokens minus one. It requires complete timing coverage and exactly one token in each of the first and last chunks. |
| ITL (ms) | Observable interval between consecutive single-token chunks. |
| Token throughput (tokens/s) | Reported input, output, or total tokens divided by the sum of measured repetition durations. |
| Request throughput (requests/s) | Successful completions divided by the same duration. |
| Goodput and SLO attainment | Rate and percentage of scheduled requests whose completions satisfy every configured request-level threshold. |

Time is recorded from the benchmark client. Stream transport and chunking affect timing resolution. Missing observations are exported as JSON null or an empty CSV cell. The repetition window includes delays spent scheduling or waiting for measured requests. Each trace or engine result has independent provenance.

Latency summaries export minimum, maximum, mean, median, sample standard deviation, linearly interpolated percentiles and a normal-approximation 95% interval for the mean from at least two observations. A pooled request interval describes these observations. Use independent repetitions as the experimental unit for inference across runs. Goodput and SLO attainment remain unavailable when missing observations prevent determining whether every request met its thresholds.

## Artifacts

Results are organized by system, model, engine, precision, GPU count, parallelism and workload, with an exclusive directory per run. The versioned aggregate JSON and flattened CSV are accompanied by request JSONL, the requested experiment configuration, structured execution logs and available client or benchmark host metadata. The simulated engine labels all its benchmark results `synthetic`. Hardware timelines, KV utilization, energy, cost and scaling comparisons require additional evidence and are outside Phase 1.
