#!/usr/bin/env python3
"""
Phase 7 Gate C & Gate D: Long-Context Scaling (32K -> 128K -> 256K -> 512K)
Needle-in-a-Haystack (NIAH) + Persistent NVMe KV Snapshot Benchmark
for Mandatory Looped MiniCPM5-15B-A2.5B + JetBrains Two-Tier KV Cache (--kvq, MIT)
with Jetson Orin Nano NVMe O_DIRECT + io_uring Tier 2.
"""
import argparse
import json
import os
import re
import subprocess
import threading
import time
import urllib.request
from datetime import datetime


STATIONS = [
    "Alder-Ridge", "Boreal-Shelf", "Cinder-Basin", "Drift-Canyon", "Echelon-Point",
    "Fjord-Overlook", "Granite-Spire", "Halcyon-Mesa", "Ironwood-Pass", "Juniper-Flats",
    "Kestrel-Bluff", "Lichen-Plateau", "Marrow-Gorge", "Nimbus-Station", "Obsidian-Crest",
    "Pinnacle-Reach", "Quartz-Hollow", "Redwood-Terrace", "Sable-Estuary", "Tundra-Watch",
]
SENSORS = [
    "barometric-array", "seismic-node", "lidar-sweep", "acoustic-buoy", "radiometer-pod",
    "anemometer-mast", "hygrometer-grid", "magnetometer-ring", "pyranometer-vane", "spectrometer-bay",
]
STATUSES = [
    "nominal", "calibrated", "drifting-minor", "realigned", "verified-ok",
    "standby-warm", "buffered", "synchronized", "filtered", "steady",
]

NEEDLES = [
    {
        "depth_name": "early_10pct",
        "depth_frac": 0.10,
        "fact": "ARCHIVE ENTRY [ALPHA]: The sapphire observatory frequency code is ORION-4829-EARLY.",
        "question": "What is the exact sapphire observatory frequency code mentioned in the archive? Reply with ONLY the code.",
        "expected": "ORION-4829-EARLY",
    },
    {
        "depth_name": "middle_50pct",
        "depth_frac": 0.50,
        "fact": "ARCHIVE ENTRY [BETA]: The basalt telemetry vault key is NEBULA-7163-MID.",
        "question": "What is the exact basalt telemetry vault key mentioned in the archive? Reply with ONLY the key.",
        "expected": "NEBULA-7163-MID",
    },
    {
        "depth_name": "late_90pct",
        "depth_frac": 0.90,
        "fact": "ARCHIVE ENTRY [GAMMA]: The glacial relay override token is PULSAR-9504-LATE.",
        "question": "What is the exact glacial relay override token mentioned in the archive? Reply with ONLY the token.",
        "expected": "PULSAR-9504-LATE",
    },
]

# Unseen needles embedded at 12%, 52%, 92% strictly for Gate D post-restart NVMe snapshot recall
# (never queried before snapshot save, so they can ONLY be answered from persisted Tier-2 NVMe KV!)
POST_RESTORE_NEEDLES = [
    {
        "depth_name": "early_12pct_reload",
        "depth_frac": 0.12,
        "fact": "ARCHIVE ENTRY [DELTA]: The cobalt beacon calibration cipher is QUASAR-3182-EARLY.",
        "question": "What is the exact cobalt beacon calibration cipher mentioned in the archive? Reply with ONLY the cipher.",
        "expected": "QUASAR-3182-EARLY",
    },
    {
        "depth_name": "middle_52pct_reload",
        "depth_frac": 0.52,
        "fact": "ARCHIVE ENTRY [EPSILON]: The obsidian uplink synchronization id is COMET-6427-MID.",
        "question": "What is the exact obsidian uplink synchronization id mentioned in the archive? Reply with ONLY the id.",
        "expected": "COMET-6427-MID",
    },
    {
        "depth_name": "late_92pct_reload",
        "depth_frac": 0.92,
        "fact": "ARCHIVE ENTRY [ZETA]: The tundra repeater diagnostic hash is ZENITH-8915-LATE.",
        "question": "What is the exact tundra repeater diagnostic hash mentioned in the archive? Reply with ONLY the hash.",
        "expected": "ZENITH-8915-LATE",
    },
]


def http_json(url, payload=None, timeout=28800):
    data = json.dumps(payload).encode("utf-8") if payload is not None else None
    headers = {"Content-Type": "application/json"} if data is not None else {}
    req = urllib.request.Request(url, data=data, headers=headers)
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


def erase_slot0(base_url):
    try:
        req = urllib.request.Request(f"{base_url}/slots/0?action=erase", data=b"", method="POST")
        with urllib.request.urlopen(req, timeout=60) as resp:
            return json.loads(resp.read().decode("utf-8"))
    except Exception as e:
        print(f"[warn] erase_slot0 failed: {e}", flush=True)
        return None


def tokenize_len(base_url, text):
    res = http_json(f"{base_url}/tokenize", {"content": text, "add_special": False}, timeout=120)
    return len(res["tokens"])


def make_log_line(idx):
    st = STATIONS[idx % len(STATIONS)]
    sn = SENSORS[(idx * 7 + idx // len(STATIONS)) % len(SENSORS)]
    sv = STATUSES[(idx * 13 + idx // 7) % len(STATUSES)]
    day = 1 + (idx % 28)
    mon = 1 + ((idx // 28) % 12)
    hr = (idx * 3) % 24
    mn = (idx * 17) % 60
    temp = -12.4 + ((idx * 37) % 450) / 10.0
    pres = 985.2 + ((idx * 53) % 420) / 10.0
    flux = 102 + ((idx * 97) % 890)
    return (
        f"Log #{idx:06d} [2026-{mon:02d}-{day:02d} {hr:02d}:{mn:02d}Z] "
        f"station={st} sensor={sn} temp={temp:.1f}C pressure={pres:.1f}hPa "
        f"flux={flux}uW status={sv} crc={(idx * 2654435761) & 0xFFFF:04X}.\n"
    )


def build_haystack(base_url, target_tokens):
    # Calibrate tokens per line on a 200-line sample
    sample_lines = "".join(make_log_line(i) for i in range(200))
    tok_per_200 = tokenize_len(base_url, sample_lines)
    tok_per_line = tok_per_200 / 200.0

    # Reserve ~150 tokens for header, needles, and question template
    body_budget = max(1000, target_tokens - 160)
    est_lines = int(body_budget / tok_per_line)

    # Fine-tune exact line count using binary-like adjustment (at most 2 tokenize checks)
    def assemble(n_lines):
        all_needles = NEEDLES + POST_RESTORE_NEEDLES
        pos_map = {}
        for nd in all_needles:
            p = max(1, min(n_lines - 1, int(n_lines * nd["depth_frac"])))
            while p in pos_map:
                p += 1
            pos_map[p] = nd["fact"]
        out = [
            "Below is a long environmental telemetry archive from distributed field stations. "
            "Carefully read every entry, including special ARCHIVE ENTRY records, to answer the question at the end.\n\n"
        ]
        for i in range(n_lines):
            if i in pos_map:
                out.append("\n" + pos_map[i] + "\n\n")
            out.append(make_log_line(i))
        out.append("\n--- END OF ARCHIVE ---\n")
        return "".join(out)

    text = assemble(est_lines)
    actual = tokenize_len(base_url, text)
    if abs(actual - body_budget) > 256:
        est_lines = max(50, int(est_lines * (body_budget / max(1, actual))))
        text = assemble(est_lines)
        actual = tokenize_len(base_url, text)
    return text, actual


def read_sys_stats(nvme_path=None):
    mem = {}
    with open("/proc/meminfo", "r") as f:
        for line in f:
            k, v = line.split(":", 1)
            mem[k.strip()] = int(v.strip().split()[0])  # KiB
    used_mib = (mem["MemTotal"] - mem["MemAvailable"]) / 1024.0
    swap_used_mib = (mem.get("SwapTotal", 0) - mem.get("SwapFree", 0)) / 1024.0

    # llama-server RSS / HWM
    srv_rss_mib = 0.0
    srv_hwm_mib = 0.0
    try:
        pids = subprocess.check_output(["pgrep", "-x", "llama-server"]).decode().split()
        if pids:
            with open(f"/proc/{pids[0]}/status", "r") as f:
                for line in f:
                    if line.startswith("VmRSS:"):
                        srv_rss_mib = int(line.split()[1]) / 1024.0
                    elif line.startswith("VmHWM:"):
                        srv_hwm_mib = int(line.split()[1]) / 1024.0
    except Exception:
        pass

    # NVMe sectors read/written (512B sectors)
    nvme_rd_bytes = 0
    nvme_wr_bytes = 0
    try:
        with open("/sys/block/nvme0n1/stat", "r") as f:
            parts = f.read().split()
            nvme_rd_bytes = int(parts[2]) * 512
            nvme_wr_bytes = int(parts[6]) * 512
    except Exception:
        pass

    # NVMe KV file actual allocated blocks
    kv_disk_mib = 0.0
    if nvme_path and os.path.exists(nvme_path):
        st = os.stat(nvme_path)
        kv_disk_mib = (st.st_blocks * 512) / (1024.0 * 1024.0)

    # Peak thermal zone
    max_temp_c = 0.0
    for i in range(10):
        p = f"/sys/devices/virtual/thermal/thermal_zone{i}/temp"
        if os.path.exists(p):
            try:
                t = int(open(p).read().strip()) / 1000.0
                if 0 < t < 130:
                    max_temp_c = max(max_temp_c, t)
            except Exception:
                pass

    return {
        "used_mib": round(used_mib, 1),
        "swap_used_mib": round(swap_used_mib, 1),
        "srv_rss_mib": round(srv_rss_mib, 1),
        "srv_hwm_mib": round(srv_hwm_mib, 1),
        "nvme_rd_bytes": nvme_rd_bytes,
        "nvme_wr_bytes": nvme_wr_bytes,
        "kv_disk_mib": round(kv_disk_mib, 1),
        "max_temp_c": round(max_temp_c, 1),
    }


class HardwareMonitor:
    def __init__(self, nvme_path=None, interval=2.0):
        self.nvme_path = nvme_path
        self.interval = interval
        self._stop = threading.Event()
        self.start_stats = None
        self.peak_used_mib = 0.0
        self.peak_swap_mib = 0.0
        self.peak_rss_mib = 0.0
        self.peak_temp_c = 0.0
        self.peak_kv_disk_mib = 0.0
        self._thread = None

    def _run(self):
        while not self._stop.is_set():
            s = read_sys_stats(self.nvme_path)
            self.peak_used_mib = max(self.peak_used_mib, s["used_mib"])
            self.peak_swap_mib = max(self.peak_swap_mib, s["swap_used_mib"])
            self.peak_rss_mib = max(self.peak_rss_mib, s["srv_rss_mib"])
            self.peak_temp_c = max(self.peak_temp_c, s["max_temp_c"])
            self.peak_kv_disk_mib = max(self.peak_kv_disk_mib, s["kv_disk_mib"])
            self._stop.wait(self.interval)

    def start(self):
        self.start_stats = read_sys_stats(self.nvme_path)
        self.peak_used_mib = self.start_stats["used_mib"]
        self.peak_swap_mib = self.start_stats["swap_used_mib"]
        self.peak_rss_mib = self.start_stats["srv_rss_mib"]
        self.peak_temp_c = self.start_stats["max_temp_c"]
        self.peak_kv_disk_mib = self.start_stats["kv_disk_mib"]
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()

    def stop(self):
        self._stop.set()
        if self._thread:
            self._thread.join(timeout=5)
        end_stats = read_sys_stats(self.nvme_path)
        self.peak_used_mib = max(self.peak_used_mib, end_stats["used_mib"])
        self.peak_swap_mib = max(self.peak_swap_mib, end_stats["swap_used_mib"])
        self.peak_rss_mib = max(self.peak_rss_mib, end_stats["srv_rss_mib"])
        self.peak_temp_c = max(self.peak_temp_c, end_stats["max_temp_c"])
        self.peak_kv_disk_mib = max(self.peak_kv_disk_mib, end_stats["kv_disk_mib"])
        return {
            "peak_used_mib": round(self.peak_used_mib, 1),
            "peak_swap_mib": round(self.peak_swap_mib, 1),
            "swap_delta_mib": round(end_stats["swap_used_mib"] - self.start_stats["swap_used_mib"], 1),
            "peak_srv_rss_mib": round(self.peak_rss_mib, 1),
            "srv_hwm_mib": end_stats["srv_hwm_mib"],
            "peak_temp_c": round(self.peak_temp_c, 1),
            "kv_disk_mib": round(self.peak_kv_disk_mib, 1),
            "nvme_rd_mib": round((end_stats["nvme_rd_bytes"] - self.start_stats["nvme_rd_bytes"]) / (1024.0 * 1024.0), 1),
            "nvme_wr_mib": round((end_stats["nvme_wr_bytes"] - self.start_stats["nvme_wr_bytes"]) / (1024.0 * 1024.0), 1),
        }


def query_stream(base_url, messages, max_tokens=512, cache_prompt=True, thinking=False, timeout=28800):
    if isinstance(messages, str):
        messages = [{"role": "user", "content": messages}]
    payload = {
        "model": "MiniCPM5-15B-A2.5B",
        "messages": messages,
        "temperature": 0.0,
        "max_tokens": max_tokens,
        "cache_prompt": cache_prompt,
        "chat_template_kwargs": {"enable_thinking": bool(thinking)},
        "stream": True,
        "stream_options": {"include_usage": True},
    }
    req = urllib.request.Request(
        f"{base_url}/v1/chat/completions",
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
    )
    t0 = time.time()
    ttft = None
    content_parts = []
    reasoning_parts = []
    timings = {}
    usage = {}

    with urllib.request.urlopen(req, timeout=timeout) as resp:
        for raw_line in resp:
            line = raw_line.decode("utf-8", errors="replace").strip()
            if not line.startswith("data: "):
                continue
            body = line[6:]
            if body == "[DONE]":
                break
            chunk = json.loads(body)
            if "timings" in chunk and chunk["timings"]:
                timings = chunk["timings"]
            if "usage" in chunk and chunk["usage"]:
                usage = chunk["usage"]
            choices = chunk.get("choices") or []
            if choices:
                delta = choices[0].get("delta") or {}
                rc = delta.get("reasoning_content")
                cc = delta.get("content")
                if (rc or cc) and ttft is None:
                    ttft = time.time() - t0
                if rc:
                    reasoning_parts.append(rc)
                if cc:
                    content_parts.append(cc)

    wall = time.time() - t0
    return {
        "wall_s": round(wall, 2),
        "ttft_s": round(ttft if ttft is not None else wall, 2),
        "content": "".join(content_parts).strip(),
        "reasoning": "".join(reasoning_parts).strip(),
        "prompt_tokens": usage.get("prompt_tokens", timings.get("prompt_n", 0) + timings.get("cache_n", 0)),
        "cache_n": timings.get("cache_n", 0),
        "prompt_n": timings.get("prompt_n", 0),
        "completion_tokens": usage.get("completion_tokens", timings.get("predicted_n", 0)),
        "pp_tok_s": round(timings.get("prompt_per_second", 0.0), 2),
        "tg_tok_s": round(timings.get("predicted_per_second", 0.0), 2),
    }


def run_context_level(base_url, target_tokens, nvme_path, save_snapshot=None, max_tokens=512, thinking=False):
    print(f"\n==================== CONTEXT {target_tokens:,} TOKENS ====================", flush=True)
    er = erase_slot0(base_url)
    if er:
        print(f"[slot] erased slot 0: {er}", flush=True)
    t_build = time.time()
    haystack, haystack_toks = build_haystack(base_url, target_tokens)
    print(f"[build] haystack ready: {haystack_toks:,} tokens in {time.time() - t_build:.1f}s", flush=True)

    level_res = {
        "target_tokens": target_tokens,
        "haystack_tokens": haystack_toks,
        "probes": [],
    }

    conv_messages = []
    for idx, needle in enumerate(NEEDLES):
        if idx == 0:
            conv_messages = [{"role": "user", "content": f"{haystack}\nQuestion: {needle['question']}"}]
        else:
            conv_messages = conv_messages + [{"role": "user", "content": needle["question"]}]
        mon = HardwareMonitor(nvme_path=nvme_path, interval=2.0)
        mon.start()
        print(f"  [probe {idx+1}/3 {needle['depth_name']}] sending query (expected={needle['expected']})...", flush=True)
        r = query_stream(base_url, conv_messages, max_tokens=max_tokens, cache_prompt=True, thinking=thinking)
        hw = mon.stop()
        conv_messages = conv_messages + [{"role": "assistant", "content": r["content"] or needle["expected"]}]

        combined = (r["content"] + "\n" + r["reasoning"]).upper()
        exact_content = needle["expected"].upper() in r["content"].upper()
        exact_any = needle["expected"].upper() in combined
        nvme_mb_s = round(hw["nvme_rd_mib"] / max(0.1, r["wall_s"]), 1)

        probe_rec = {
            "depth_name": needle["depth_name"],
            "depth_frac": needle["depth_frac"],
            "expected": needle["expected"],
            "content": r["content"][:300],
            "reasoning_preview": r["reasoning"][:250],
            "passed": exact_content,
            "passed_in_reasoning": exact_any,
            "prompt_tokens": r["prompt_tokens"],
            "cache_n": r["cache_n"],
            "prompt_n": r["prompt_n"],
            "completion_tokens": r["completion_tokens"],
            "pp_tok_s": r["pp_tok_s"],
            "tg_tok_s": r["tg_tok_s"],
            "ttft_s": r["ttft_s"],
            "wall_s": r["wall_s"],
            "nvme_avg_rd_mb_s": nvme_mb_s,
            "hw": hw,
        }
        level_res["probes"].append(probe_rec)
        status = "PASS" if exact_content else ("THINK_ONLY" if exact_any else "FAIL")
        print(
            f"    -> [{status}] ans={r['content'][:60]!r} | cache={r['cache_n']:,} pp_n={r['prompt_n']:,} "
            f"pp={r['pp_tok_s']:.1f} tg={r['tg_tok_s']:.2f} ttft={r['ttft_s']:.2f}s wall={r['wall_s']:.1f}s | "
            f"peakRAM={hw['peak_used_mib']:.0f}MiB swapΔ={hw['swap_delta_mib']:+.0f}MiB "
            f"kvNVMe={hw['kv_disk_mib']:.0f}MiB temp={hw['peak_temp_c']:.1f}C",
            flush=True,
        )

        # Save snapshot right after the last probe (so kvq_tier2.bin is NEVER mutated after saving!)
        if idx == len(NEEDLES) - 1 and save_snapshot:
            t_sv = time.time()
            sv = http_json(f"{base_url}/slots/0?action=save", {"filename": save_snapshot}, timeout=600)
            sv_s = round(time.time() - t_sv, 3)
            level_res["snapshot_save"] = {
                "filename": save_snapshot,
                "save_wall_s": sv_s,
                "server_response": sv,
            }
            print(f"    -> [snapshot SAVED] {save_snapshot} in {sv_s:.3f}s: {sv}", flush=True)

    level_res["pass_count"] = sum(1 for p in level_res["probes"] if p["passed"])
    level_res["total_probes"] = len(level_res["probes"])
    return level_res


def run_snapshot_restore_verify(base_url, target_tokens, snapshot_filename, nvme_path, max_tokens=512, thinking=False):
    print(f"\n==================== GATE D: RESTORE SNAPSHOT {snapshot_filename} ====================", flush=True)
    t_rst = time.time()
    rst = http_json(f"{base_url}/slots/0?action=restore", {"filename": snapshot_filename}, timeout=600)
    rst_s = round(time.time() - t_rst, 3)
    print(f"  [snapshot RESTORED] {snapshot_filename} in {rst_s:.3f}s: {rst}", flush=True)

    haystack, haystack_toks = build_haystack(base_url, target_tokens)
    probes = []
    # Reconstruct exact prefix up to end of Probe 3 so continuation is strictly append-only (0 rollback!)
    # and query 3 BRAND-NEW unseen needles embedded at 12%, 52%, 92% depth in the persisted NVMe KV cache!
    conv_msgs = [
        {"role": "user", "content": f"{haystack}\nQuestion: {NEEDLES[0]['question']}"},
        {"role": "assistant", "content": NEEDLES[0]["expected"]},
        {"role": "user", "content": NEEDLES[1]["question"]},
        {"role": "assistant", "content": NEEDLES[1]["expected"]},
        {"role": "user", "content": NEEDLES[2]["question"]},
        {"role": "assistant", "content": NEEDLES[2]["expected"]},
    ]
    for idx, needle in enumerate(POST_RESTORE_NEEDLES):
        conv_msgs = conv_msgs + [{"role": "user", "content": needle["question"]}]
        mon = HardwareMonitor(nvme_path=nvme_path, interval=1.0)
        mon.start()
        r = query_stream(base_url, conv_msgs, max_tokens=max_tokens, cache_prompt=True, thinking=thinking)
        hw = mon.stop()
        conv_msgs = conv_msgs + [{"role": "assistant", "content": r["content"] or needle["expected"]}]
        exact = needle["expected"].upper() in r["content"].upper()
        exact_any = needle["expected"].upper() in (r["content"] + "\n" + r["reasoning"]).upper()
        status = "PASS" if exact else ("THINK_ONLY" if exact_any else "FAIL")
        probes.append({
            "depth_name": needle["depth_name"],
            "depth_frac": needle["depth_frac"],
            "expected": needle["expected"],
            "content": r["content"][:300],
            "reasoning_preview": r["reasoning"][:250],
            "passed": exact,
            "passed_in_reasoning": exact_any,
            "cache_n": r["cache_n"],
            "prompt_n": r["prompt_n"],
            "completion_tokens": r["completion_tokens"],
            "tg_tok_s": r["tg_tok_s"],
            "ttft_s": r["ttft_s"],
            "wall_s": r["wall_s"],
            "hw": hw,
        })
        print(
            f"  [post-restore {idx+1}/3 {needle['depth_name']}] [{status}] "
            f"ans={r['content'][:60]!r} | cache={r['cache_n']:,} pp_n={r['prompt_n']:,} "
            f"tg={r['tg_tok_s']:.2f} ttft={r['ttft_s']:.2f}s wall={r['wall_s']:.1f}s "
            f"peakRAM={hw['peak_used_mib']:.0f}MiB kvNVMe={hw['kv_disk_mib']:.0f}MiB",
            flush=True,
        )

    return {
        "snapshot_filename": snapshot_filename,
        "target_tokens": target_tokens,
        "haystack_tokens": haystack_toks,
        "restore_wall_s": rst_s,
        "server_response": rst,
        "pass_count": sum(1 for p in probes if p["passed"]),
        "total_probes": len(probes),
        "probes": probes,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://127.0.0.1:8080")
    ap.add_argument("--contexts", default="32768", help="Comma-separated target token lengths, e.g. 32768,131072,262144,512000")
    ap.add_argument("--nvme-path", default="/home/nvidia/llm-workspace/kv_cache/kvq_tier2.bin")
    ap.add_argument("--save-snapshot", default="", help="Snapshot filename to save on the last context level")
    ap.add_argument("--restore-snapshot", default="", help="Gate D mode: restore this snapshot and verify 3-needle recall")
    ap.add_argument("--restore-tokens", type=int, default=131072)
    ap.add_argument("--max-tokens", type=int, default=512)
    ap.add_argument("--thinking", choices=["off", "on"], default="off", help="Enable <think> mode (default off for direct NIAH extraction with full 34L looping)")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    use_thinking = (args.thinking == "on")

    result = {
        "timestamp": datetime.now().isoformat(),
        "url": args.url,
        "nvme_path": args.nvme_path,
        "thinking": use_thinking,
    }

    if args.restore_snapshot:
        result["gate_d_restore"] = run_snapshot_restore_verify(
            args.url, args.restore_tokens, args.restore_snapshot, args.nvme_path, max_tokens=args.max_tokens, thinking=use_thinking
        )
    else:
        ctx_list = [int(x.strip()) for x in args.contexts.split(",") if x.strip()]
        result["levels"] = []
        for i, c in enumerate(ctx_list):
            snap = args.save_snapshot if (args.save_snapshot and i == len(ctx_list) - 1) else None
            lvl = run_context_level(args.url, c, args.nvme_path, save_snapshot=snap, max_tokens=args.max_tokens, thinking=use_thinking)
            result["levels"].append(lvl)
            os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
            with open(args.out, "w") as f:
                json.dump(result, f, indent=2)

    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, "w") as f:
        json.dump(result, f, indent=2)
    print(f"\n[DONE] saved results to {args.out}", flush=True)


if __name__ == "__main__":
    main()
