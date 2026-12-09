"""Drive the M0 pod through Runpod's REST API v2 from any machine (stdlib only).

  RUNPOD_API_KEY=... python runpod/pod.py gpus                    # H100 price and availability per data center
  python runpod/pod.py volume [--dc US-TX-3]                     # find or create the 150 GB network volume
  python runpod/pod.py up                                        # a 1x H100 pod with the volume at /workspace
  python runpod/pod.py exec POD 'nvidia-smi'                     # a short command (the API waits at most 25 s)
  python runpod/pod.py run POD JOB 'bash /workspace/supermimic/runpod/m0.sh all'   # detached, logs to /workspace/jobs/JOB.log
  python runpod/pod.py tail POD JOB                              # last lines of a job's log and its exit code once done
  python runpod/pod.py status POD | stop POD | terminate POD | cost POD

exec forwards R2_* (and RUNPOD_API_KEY, RUNPOD_POD_ID for m0.sh all's
self-termination) from this environment for that command only, so no secret is
stored in the pod's configuration.
"""

from __future__ import annotations

import argparse
import json
import os
import shlex
import sys
import urllib.error
import urllib.parse
import urllib.request

API = "https://api.runpod.io/v2"
GPU = os.environ.get("M0_GPU", "NVIDIA H100 80GB HBM3")
VOLUME_NAME = os.environ.get("M0_VOLUME", "supermimic")
VOLUME_GB = int(os.environ.get("M0_VOLUME_GB", "150"))
# A bare CUDA userspace; bootstrap.sh installs git, uv and rclone. torch 2.15's
# wheels bundle CUDA 13.2, so the host driver must be CUDA >= 13.0.
IMAGE = os.environ.get("M0_IMAGE", "nvidia/cuda:13.0.2-base-ubuntu24.04")
MIN_CUDA = os.environ.get("M0_MIN_CUDA", "13.0")
FORWARD = (
  "R2_ACCOUNT_ID",
  "R2_ACCESS_KEY_ID",
  "R2_SECRET_ACCESS_KEY",
  "R2_BUCKET",
  "RUNPOD_API_KEY",
)


def call(method: str, path: str, body: dict | None = None, query: dict | None = None):
  url = API + path + ("?" + urllib.parse.urlencode(query) if query else "")
  req = urllib.request.Request(
    url,
    method=method,
    data=json.dumps(body).encode() if body is not None else None,
    headers={
      "Authorization": f"Bearer {os.environ['RUNPOD_API_KEY']}",
      "Content-Type": "application/json",
    },
  )
  try:
    with urllib.request.urlopen(req, timeout=900) as r:
      raw = r.read()
  except urllib.error.HTTPError as e:
    sys.exit(
      f"{method} {path}: HTTP {e.code}: {e.read().decode(errors='replace')[:2000]}"
    )
  return json.loads(raw) if raw else {}


def gpus(_):
  out = call(
    "GET",
    "/catalog/gpus",
    query={"include": "AVAILABILITY", "product": "POD", "cloud": "SECURE"},
  )
  for g in out.get("gpus", []):
    if "H100" in g["id"]:
      dcs = ", ".join(
        f"{d['id']}:{d.get('availability')}" for d in g.get("dataCenters", [])
      )
      print(
        f"{g['id']}: ${g.get('price', {}).get('secure')}/h {g.get('availability')} [{dcs}]"
      )


def volume(a):
  vols = call("GET", "/network-volumes")
  vols = vols.get("networkVolumes", vols) if isinstance(vols, dict) else vols
  for v in vols:
    if v.get("name") == VOLUME_NAME:
      print(json.dumps(v))
      return
  if not a.dc:
    sys.exit(
      "no volume yet: pass --dc (a data center with H100 availability, see gpus)"
    )
  print(
    json.dumps(
      call(
        "POST",
        "/network-volumes",
        {"name": VOLUME_NAME, "size": VOLUME_GB, "dataCenter": a.dc},
      )
    )
  )


def up(a):
  body = {
    "name": a.name,
    "cloud": "SECURE",
    "image": IMAGE,
    "entrypoint": ["/bin/bash", "-c"],
    "cmd": ["sleep infinity"],
    "disk": 40,
    "gpu": {"id": GPU, "count": 1, "minCudaVersion": MIN_CUDA},
    "mounts": {"network": [{"volumeId": a.volume, "path": "/workspace"}]},
  }
  print(json.dumps(call("POST", "/pods", body)))


def _exec(pod: str, cmd: str, timeout: int = 25) -> dict:
  env = {k: os.environ[k] for k in FORWARD if os.environ.get(k)}
  env["RUNPOD_POD_ID"] = pod
  return call(
    "POST",
    f"/pods/{pod}/exec",
    {"command": ["bash", "-lc", cmd], "timeoutSeconds": timeout, "env": env},
  )


def exec_(a):
  out = _exec(a.pod, a.cmd, a.timeout)
  sys.stdout.write(out.get("stdout", ""))
  sys.stderr.write(out.get("stderr", ""))
  if out.get("timedOut"):
    sys.exit("[pod] exec stopped waiting; the command may still run")
  sys.exit(out.get("exitCode") or 0)


def run(a):
  log = f"/workspace/jobs/{a.job}"
  cmd = f"mkdir -p /workspace/jobs && rm -f {log}.rc && setsid nohup bash -lc {shlex.quote(a.cmd + f'; echo $? > {log}.rc')} > {log}.log 2>&1 < /dev/null & echo started"
  out = _exec(a.pod, cmd)
  print(out.get("stdout", "").strip(), out.get("stderr", "").strip())


def tail(a):
  log = f"/workspace/jobs/{a.job}"
  out = _exec(
    a.pod,
    f"tail -n {a.n} {log}.log; echo; echo rc=$(cat {log}.rc 2>/dev/null || echo running)",
  )
  print(out.get("stdout", ""), out.get("stderr", ""))


def status(a):
  print(json.dumps(call("GET", f"/pods/{a.pod}"), indent=1))


def action(name):
  return lambda a: print(
    json.dumps(call("POST", f"/pods/{a.pod}/action", {"action": name}))
  )


def cost(a):
  print(json.dumps(call("GET", "/billing/pods", query={"podId": a.pod}), indent=1))


def main():
  p = argparse.ArgumentParser()
  sub = p.add_subparsers(required=True)
  sub.add_parser("gpus").set_defaults(f=gpus)
  v = sub.add_parser("volume")
  v.add_argument("--dc")
  v.set_defaults(f=volume)
  u = sub.add_parser("up")
  u.add_argument("--volume", required=True)
  u.add_argument("--name", default="supermimic-m0")
  u.set_defaults(f=up)
  e = sub.add_parser("exec")
  e.add_argument("pod")
  e.add_argument("cmd")
  e.add_argument("--timeout", type=int, default=25)
  e.set_defaults(f=exec_)
  r = sub.add_parser("run")
  r.add_argument("pod")
  r.add_argument("job")
  r.add_argument("cmd")
  r.set_defaults(f=run)
  t = sub.add_parser("tail")
  t.add_argument("pod")
  t.add_argument("job")
  t.add_argument("-n", type=int, default=40)
  t.set_defaults(f=tail)
  for name, f in [
    ("status", status),
    ("stop", action("stop")),
    ("terminate", action("terminate")),
    ("cost", cost),
  ]:
    s = sub.add_parser(name)
    s.add_argument("pod")
    s.set_defaults(f=f)
  a = p.parse_args()
  a.f(a)


if __name__ == "__main__":
  main()
