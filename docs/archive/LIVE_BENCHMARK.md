# Live controlled comparison: observed, not a general benchmark

> **Archived (v0.3.2).** This records a historical, mostly rate-limited comparison of the backend optimizer under a model configuration that no longer exists. It is not evidence for the current backend or for `vexel-cli`. Current measurements are in the [repository README](../../README.md).

Source: observed live tool results and the measurements documented below. The temporary repetition JSON was discarded by the sandbox during code generation and is not available as an evidence artifact. This is the `null-config-crash` controlled debugging fixture, not a verified repair of a real application. The runs used `gemini-3-flash-preview`, temperature 0, up to three steps **per arm**, `use_analyzer=true`, and four attempted baseline-versus-Vexel pairs via `POST /v1/demo/run` in `execution_mode="llm"` (with `attempt_llm=false`). The arms run independently. Only **one of four attempted pairs** completed both arms successfully; repetitions 2, 3, and 4 encountered provider `rate_limited` failures. Do not treat attempted pairs as successful replicates.

## Repetition 1 — the only comparable pair

| Recorded measure | Normal Agent (baseline) | Agent + Vexel |
| --- | ---: | ---: |
| Provider status; completed steps | success; 3/3 | success; 3/3 |
| Main input tokens | 776 | 665 |
| Main output tokens | 1,274 | 1,033 |
| Analyzer input / output tokens | 0 / 0 | 0 / 0 |
| Total reported tokens (main + analyzer) | 2,050 | 1,698 |
| Main request latency | 9503.4998 ms | 7815.8453 ms |
| Whole-arm execution time | 9505.4865 ms | 7822.2776 ms |
| Context compression ratio | not applicable | 0.848123 |
| Decisions: KEEP / COMPRESS / DROP | not applicable | 14 / 0 / 1 |
| Reacquisitions | 0 | 0 |
| Rubric `task_success` | false | false |
| Rubric `correctness_score` | 0.5 | 0.5 |
| Missing rubric requirements | `missing_configuration_hypothesis`, `verify_configuration` | `missing_configuration_hypothesis`, `verify_configuration` |
| Main / analyzer / total USD cost | unavailable / unavailable / unavailable | unavailable / unavailable / unavailable |

Net reported tokens saved for **this pair only**: 2,050 − 1,698 = **352** (111 input and 241 output). This is one observed difference, **not** evidence of typical token savings, a statistically valid outcome, or improved correctness. Measured time differences likewise describe only this pair; they are not a general latency claim. The score evaluates four lexical checks of the final answer to a synthetic fixture, not a root-cause diagnosis, implemented fix, or actual fix verification. Both arms failed the same two checks.

Although `use_analyzer` was true, the analyzer was **ROI-ineligible on the completed pair**: `analyzer_calls` was 0, and its measured input/output usage was 0/0. This is **not** a successful analyzer benchmark. USD main, analyzer, total and net savings estimates are **unavailable**, not $0: actual input and output prices were not configured (`pricing_status: not_configured`). Zero analyzer usage on the completed pair must not be confused with a priced zero-cost result.

A **separate, standalone real analyzer request**, outside the controlled benchmark, used a long synthetic observation and ROI-eligible settings. It returned `status: optimized`, `analyzer_calls: 1`, `analyzer_total_tokens: 589`, and a `COMPRESS` decision. This establishes that an eligible analyzer request succeeded in isolation; it is **not** another benchmark pair, does not change the completed pair's zero analyzer calls, and provides no paired savings, correctness, or cost result.

## Incomplete attempts — excluded from paired means

| Repetition | Baseline | Vexel | Comparable? |
| --- | --- | --- | --- |
| 2 | `failed:rate_limited`; 0/3 steps completed | `failed:rate_limited`; 1/3 steps completed | No |
| 3 | `failed:rate_limited`; 0/3 steps completed | `failed:rate_limited`; 0/3 steps completed | No |
| 4 | success; 3/3 steps completed; 769 main input, 1,262 main output, 2,031 total tokens; 9070.5869 ms execution; `task_success=false`, `correctness_score=0.5`, missing `missing_configuration_hypothesis` and `verify_configuration` | `failed:rate_limited`; 0/3 steps completed; 0 returned/accumulated usage; 184.7687 ms execution; `task_success=null`, `correctness_score=null` | No |

Repetition 2's Vexel arm has partial reported usage from its one completed provider step (160 input, 508 output, 668 total); its baseline completed none. Repetition 3 completed no provider step in either arm. Repetition 4's successful baseline is not a comparable pair because Vexel failed before completing a step; its net savings are unavailable. Failed requests did **not** return provider usage metadata; displayed zero aggregates for an arm with no completed step mean *no reported usage was accumulated*, **not** proof that the failed request consumed zero provider tokens or cost nothing. All three incomplete pairs have unavailable paired net savings, not zero savings; rubric outcomes are unavailable for their incomplete arms (including both arms in repetitions 2 and 3). None belongs in a comparable-pair mean.

**Outcome:** the required three or more successful repetitions were **not achieved** because of provider rate limits. Across four attempted pairs, just one was comparable; there is no statistically valid savings, latency, or correctness conclusion.

## Separate post-role-split attempt — not part of the four pre-split repetitions

One additional controlled `null-config-crash` pair was attempted with the same conditions for both arms: `max_steps=3`, `timeout_ms=12000`, main model `gemini-3.1-pro-preview` (Pro), and analyzer model configured as `gemini-3.8-flash`. These results are **not combined numerically** with the four pre-split attempts above.

| Recorded measure | Normal Agent (baseline) | Agent + Vexel |
| --- | --- | --- |
| `llm_status`; completed steps | `failed:rate_limited`; 0/3 | `failed:rate_limited`; 0/3 |
| Analyzer calls | 0 | 0 |
| Failed-request provider usage | not returned | not returned |
| Usage status; total tokens | `incomplete`; `null` | `incomplete`; `null` |
| Main / analyzer / total USD cost | `null` / `null` / `null` | `null` / `null` / `null` |

Paired net token savings and net USD savings: **`null` / `null`**. The pair is **not comparable** and records **no successful arm**. Zero completed steps and zero analyzer calls do not establish zero provider tokens consumed or zero charges for the rejected main-model requests; no provider usage was returned. The configured Flash analyzer was not invoked in this pair. No task fix was verified.

Separately, an ROI-eligible real `gemini-3.8-flash` analyzer attempt returned `provider_unavailable` and fell back to **KEEP ALL** (`analyzer_fallback_keep_all`); its usage was incomplete and its cost unavailable. Another standalone analyzer attempt using the alternate `gemini-3-flash-preview` was `rate_limited` and also fell back to KEEP ALL with incomplete usage. Neither analyzer attempt is a controlled pair or an additional benchmark repetition; neither supports an analyzer savings or success claim.

## Separate current-runtime preflight and role smoke — not a benchmark pair

This is a **new, independent check**, not an update to the four pre-split repetitions or the earlier post-split pair. The current runtime used the existing connected `GOOGLE_API_KEY` fallback (credential **source name only**); no second key or model substitution was used. Both configured model IDs, main `gemini-3.1-pro-preview` and analyzer `gemini-3.8-flash`, appeared in the provider's model list. Listing establishes visibility, **not** successful generation or project quota.

Initial 7-second deadline diagnostics returned HTTP 400 `INVALID_ARGUMENT` for both roles: the provider requires at least 10 seconds. These were **neither smoke nor benchmark successes**. The application now clamps request timeouts to at least 10 seconds. With a valid 15-second deadline and one SDK attempt per request, minimal preflight generation returned main HTTP 429 `RESOURCE_EXHAUSTED` with quota/billing wording, and Flash HTTP 503 `UNAVAILABLE` with high-demand wording. Neither preflight response was a success.

A subsequent **server-side role smoke**, also using a valid 15-second timeout, allowed at most two application attempts per role (one SDK attempt each):

| Role | Observed smoke outcome | Usage |
| --- | --- | --- |
| Main (`gemini-3.1-pro-preview`) | Failed on attempt 1: `quota_exhausted`, HTTP 429 `RESOURCE_EXHAUSTED`. The structured 48-second retry delay exceeded the 5-second in-process backoff cap, so no second attempt was made. | No provider usage returned; `usage_status=incomplete`. |
| Analyzer (`gemini-3.8-flash`) | Attempt 1: HTTP 503 `UNAVAILABLE`. Attempt 2: real valid JSON protected `KEEP` response; `analyzer_valid_decision=true`. | `usage_status=incomplete` across attempts because the failed first attempt returned no usage. |

**One of two role smoke responses succeeded; the combined smoke exit was nonzero.** This was a direct protected-ID validation probe, not a normal ROI-gated agent run. No comparable Normal-vs-Vexel pair was attempted in this check: **zero new completed paired attempts**, no three-repetition benchmark, and no new token-savings, USD-cost, or correctness claim. Before retrying the main role, check that project's main-model quota, billing, and access, or wait for the quota to reset. A second key and a silent model change are not required or implied.

## NEW: Flash / Flash-Lite live checks — separate from all earlier results

The following reports **only the supplied executed live-check outputs** for the newly selected models; it does not revise or aggregate any earlier Pro/Flash or pre-split observations. Both exact model IDs, main `gemini-3.8-flash` and analyzer `gemini-3.5-flash-lite`, appeared in the model listing for the connected `GOOGLE_API_KEY` fallback (credential source **name only**). Listing alone does not establish quota or availability at other times. The successful smoke responses below establish that generation worked for those individual requests. No raw credential, prompt, or provider response content is recorded: only response/validation outcomes, safe diagnostics, timings, and returned usage metadata.

### Two separate, single-request role smokes

Each smoke used a valid **15-second provider deadline**. These were standalone checks, not steps of the controlled pair or an ROI-gated analyzer invocation.

| Observed measure | Main smoke | Analyzer smoke |
| --- | --- | --- |
| Exact model | `gemini-3.8-flash` | `gemini-3.5-flash-lite` |
| Result / attempts | Success on attempt 1 | Success on attempt 1; valid protected `KEEP` JSON decision |
| Elapsed | 4686.9279 ms | 664.4558 ms |
| Provider input tokens | 9 | 20 |
| Provider output tokens | 328 (30 candidates + 298 thoughts) | 15 (15 candidates + 0 thoughts) |
| Provider total tokens | 337 | 35 |
| Usage status | Complete | Complete |

### One attempted three-step `null-config-crash` Normal-vs-Vexel pair

Exactly **one pair** was attempted with `run_llm_pair`: independent Normal (baseline) and Vexel arms, at most three steps each; main `gemini-3.8-flash`, analyzer configured as `gemini-3.5-flash-lite`, and a valid **15-second per-request** provider deadline. Natural default ROI settings were `min_savings=80`, `min_ratio=2.0`, `estimated_analyzer_tokens=250`; **no ROI override** was used. Pair status was **failed / noncomparable**.

| Observed measure | Normal Agent (baseline) | Agent + Vexel |
| --- | --- | --- |
| Main model outcome | HTTP 503 `UNAVAILABLE` / `provider_unavailable` after **two bounded attempts**, before any step completed | One successful main step; next main request failed HTTP 504 `DEADLINE_EXCEEDED` / `timeout` after **two bounded attempts** |
| Completed steps | 0/3 | 1/3 |
| Returned provider usage from successful steps | None returned | Main: 160 input, 530 output, 690 total tokens from the one completed step |
| Whole-arm elapsed | 6237.0524 ms | 38955.5279 ms |
| Overall usage status | Incomplete | Incomplete (failed subsequent request returned no usage) |
| Analyzer calls in pair | 0 | 0 |
| Context decisions KEEP / COMPRESS / DROP | 0 / 0 / 0 | 8 / 0 / 0 |
| Reacquisitions | 0 | 0 |
| `task_success` / `correctness_score` | `null` / `null` (`incomplete_run`) | `null` / `null` (`incomplete_run`) |
| Main / analyzer / total USD cost | Unavailable / unavailable / unavailable | Unavailable / unavailable / unavailable |

The Vexel optimization events for steps **0 and 1** each reported `roi_status=below_threshold`; therefore the configured Flash-Lite analyzer **was not called** in this pair (`analyzer_calls=0`) and contributed **no analyzer tokens to the recorded step aggregates**. Zero analyzer calls neither demonstrates analyzer efficacy nor implies that the separate successful analyzer smoke was part of this pair. The observed 690 Vexel main tokens are *partial successful-step usage*, not a completed-arm total. No provider usage was returned for the failed baseline request or the failed subsequent Vexel request: an empty or zero accumulated counter is **not** evidence of zero tokens consumed or billed by either failed request.

**Paired net tokens saved: `null`; paired net USD cost saved: `null`.** Neither arm completed the controlled task, so the pair cannot support paired savings, latency, or correctness comparisons. Costs are unavailable: prices were unspecified and the pair's provider usage is incomplete; do not present them as $0. **No new pair completed, and no 3–5-repetition benchmark was run.**
