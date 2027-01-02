# PTZ control & telemetry latency audit — decisions

*Audit note, 2026-12-10. Scope: every point on the hot path where a synchronous
transport call can stall the capture thread, and where the same camera is queried
redundantly while tracking is running. All line numbers verified against tree
`fix/engine-start-without-camera-perm-scipy`; sibling WIP files
(`virtual.py`, `lifecycle.py`, `inference_scheduler.py`) excluded from this audit.*

## Problem

Tracking smoothness on physical cameras is bounded by two transport shapes that
exist today:

1. **Unbounded SOAP calls.** The ONVIF backend builds its zeep client with no
   transport timeout, so every `ContinuousMove` / `Stop` / `GetStatus` blocks the
   calling thread for as long as the camera takes to answer — forever, if it hangs.
   The control loop and the telemetry loop both live on threads that must keep
   running for a camera that stopped responding (stop-on-loss, heartbeat gating,
   watchdogs all depend on those threads staying alive).
2. **Redundant position queries on the hot path.** When `cfg.soft_limits` is set,
   the controller re-queries `get_position()` up to 4 times per tick (a synchronous
   round-trip each); telemetry (`_ptz_state`) issues another full `GetStatus` per
   ~10 Hz tick on the capture thread. A slow camera multiplies into frame drops
   and jumpy velocity output, exactly where smoothness is decided.

The rest of the stack (virtual/VISCA backends, ONVIF) already follows one design:
a bounded socket with an explicit per-call timeout, one connection attempt at a
time under a lock, and errors that never escape into the caller. The ONVIF and
controller/telemetry paths are the two places that deviate.

## Evidence

### Transport layer (verified in `.venv` site-packages)

- zeep sets **no** per-call timeout by default: `Transport.__init__` accepts
  `timeout=300` (WSDL load only) and `operation_timeout=None`, and `Transport.get`
  / `Transport.post` pass `timeout=self.operation_timeout` verbatim to
  `requests` — i.e. `timeout=None`, unbounded, on every SOAP POST/GET
  (`zeep/transports.py:44,66,85`).
- onvif-zeep forwards the transport but never adds its own timeout:
  `ONVIFService.__init__` stores whatever `transport=` you give it and builds
  `ClientType(wsdl=url, wsse=wsse, transport=transport, settings=settings)`
  (`onvif/client.py:88-114`); `ONVIFCamera.__init__` likewise
  (`onvif/client.py:195-197`). Default `CachingClient` (no_cache=False) also
  creates a plain `Transport()` internally when nothing is injected.
- onvif's own per-op wrapper can fire-and-forget: `ONVIFService` wraps every
  operation and, when built with `daemon=True`, runs each SOAP call on a detached
  daemon thread and returns `None` immediately (`onvif/client.py:145-152`) —
  invisible failures, results dropped, and the caller thinks the command landed.
  The AutoPTZ ONVIF backend never passes `daemon=True` (good — it always waits
  synchronously), but it also never passes `transport=`, so the unbounded default
  applies.

### Current call sites

| Caller | Method | Path | Cost when camera hangs |
|---|---|---|---|
| `ptz/controller.py:904-913` | `get_position()` ×4 per tick (soft-limit block) | `ptz-ctrl` thread, under `_ptz_lock` | blocks the control loop until the OS gives up (never, with `timeout=None`) |
| `camera_worker.py:6473` | `get_position()` per telemetry tick (~10 Hz) | capture thread, under `_ptz_lock` | stalls capture; same unbounded wait |
| `camera_worker.py:4332,6288` | `stop()` | control/teardown threads | silent `except Exception: pass` (`onvif_ptz.py:164-165`) |

### Code-level gaps in `autoptz/engine/ptz/onvif_ptz.py`

- The module docstring (lines 14-17) claims "Transport errors in move_velocity /
  stop are caught and logged at WARNING (throttled)"; in fact only
  `move_velocity` wraps its SOAP call (lines 131-144). `stop` swallows every
  error with a bare `except Exception: pass` and no logging (155-165);
  `move_absolute` (146-153), `goto_preset` (179-184), `save_preset` (186-191),
  and `get_position` (already returns `None` on error, 167-177) raise or
  disappear respectively, and none log at all.
- There is no reconnect gating (`ReconnectPolicy`) and no `close()` teardown of
  the underlying zeep session — the class never closes the request session it
  holds, and `stop()`'s `except Exception: pass` hides whether the "halt"
  actually reached the camera.
- `_CONTINUOUSMOVE_TIMEOUT: timedelta = timedelta(seconds=1)` (line 33) is the
  camera-side dead-man switch in the ONVIF spec sense (`ContinuousMove` stops
  1 s after the last command) — **not** a transport timeout; the docstring's
  "Safety" paragraph conflates the two.

### Bounded model to mirror (existing, verified)

`ptz/visca_ip.py` is the codebase's canonical bounded transport:
`socket.timeout = 2.0` on the wire, every `_send` / `_query` under a per-instance
`threading.Lock`, one reconnect attempt per failure, `ReconnectPolicy`
(`ptz/reconnect.py`, 49 lines, base 1 s → cap 30 s) gating retries, and the
public promise that "Neither move_velocity nor stop ever raise into the caller"
(see header and `_send`/`_query` error paths, lines 127-263). The VISCA-USB and
NDI backends follow the same non-raising, best-effort convention.

## Decision: fix the two transport gaps, do not restructure the pipeline

- **No rewrite of `camera_worker.py`'s threading model.** The 6.5k-line worker
  and its supervisor/pump architecture stay as they are (fable ADR-004:
  mechanical extraction only, with measured evidence; this audit finds no
  problem that threading changes would fix).
- **Fix 1 — bound every ONVIF transport call at one injection point.**
  Construct a single zeep `Transport` subclass (or directly configured
  `Transport`) with `operation_timeout=2.0 s` (aligned with visca_ip), inject it
  via `ONVIFCamera(..., transport=...)`, and route every SOAP call site through
  one `_call()` helper inside `ONVIFPTZBackend` so error handling and logging are
  uniform. On error: log a throttled WARNING (the existing `_LOG_THROTTLE_S`
  pattern), never raise, never block the control loop past the timeout.
- **Fix 2 — single position read per tick in the controller.** Cache the
  `get_position()` result for the current tick inside `_compute`, so the
  soft-limit block costs at most one synchronous query per tick regardless of
  how many branches read position (today: up to 4).
- **Fix 3 — TTL-cached telemetry position.** `_ptz_state()` reuses a cached
  backend position while it is fresh (telemetry period ≫ query period), so a
  hung/slow camera degrades telemetry to "last known position" instead of
  blocking the capture thread on every ~10 Hz tick.

## Prioritization: (Impact + Risk) × (6 − Effort)

| # | Fix | Impact | Risk | Effort (1-6) | Score |
|---|---|---|---|---|---|
| 1 | Bounded ONVIF transport (single point) | 9 | 8 (hung camera stalls the loop; silent no-ops) | 2 (one helper + `transport=`) | 14 |
| 2 | Controller single-read tick | 6 | 6 (soft-limit block only; silent tick-rate loss) | 2 (cache per tick) | 6 |
| 3 | TTL telemetry cache | 5 | 6 (capture thread stall on slow camera) | 3 (cache + lock care) | 3 |

All three are in one PR-sized change: `onvif_ptz.py` (~40 lines), `controller.py`
(~10 lines), `camera_worker.py` (~15 lines), plus mocked tests. No public
signatures change; the ABC in `base.py` is untouched.

## Verification

- `tests/test_onvif_ptz.py` (new, mocked `ONVIFCamera`): every backend method
  calls `create_type`/the SOAP op on the injected client, `get_position` returns
  `None` on transport error (never raises), `stop()` logs and swallows, and the
  client is created with a `transport=` whose `operation_timeout == 2.0`.
- `tests/test_ptz.py` (extended): soft-limit branch issues **one**
  `get_position()` per `_compute` call (mock asserts call count == 1), and a
  raising `get_position` degrades to "no position" instead of crashing the
  controller tick.
- `tests/test_ptz_factory.py` telemetry contract (784-802) re-run: backend
  position / last-command fallback / empty-when-no-PTZ unchanged.
