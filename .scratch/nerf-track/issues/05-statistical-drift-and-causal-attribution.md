# 05: Statistical Drift Engine & Causal Attribution

**What to build:** A pure-Python statistical drift detection and causal attribution engine tailored to low-frequency, small-sample monitoring alongside instant zero-lag hard alerts for backend swaps and long-context thinking cliffs.

**Blocked by:** 01

**Status:** ready-for-agent

- [ ] Implements Wilson CIs, Evan Miller item-clustered paired difference SEs, mid-p McNemar, Page-Hinkley, Beta-Bernoulli BOCPD, Welch's t-test, Cliff's delta, and Benjamini-Hochberg FDR
- [ ] Emits instant hard alerts: `BACKEND_MODEL_SWAP`, `PROVIDER_ROUTE_CHANGE`, `LONG_CONTEXT_THINKING_CLIFF`, `CLI_OR_SDK_VERSION_CHANGE`, `REASONING_TRUNCATION`
- [ ] Diagnoses cross-interface divergence (`HARNESS_OR_ROUTING_DRIFT`, `AGGREGATOR_PROVIDER_DRIFT`, `CORE_MODEL_DRIFT`, `PLATFORM_WIDE_SHIFT`, `NO_DRIFT`, `SINGLE_PROVIDER_ONLY`)
- [ ] Verified against independent analytical values and synthetic drift scenarios
