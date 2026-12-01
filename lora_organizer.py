#!/usr/bin/env python3
"""
LoRA Organizer
- Recursively scans .safetensors files.
- Reads the safetensors JSON header without loading tensor weights.
- Uses embedded metadata first; Civitai bulk SHA256 lookup is a fallback.
- Renames each .safetensors file and same-stem .png/.json sidecars together.
- Never moves folders, overwrites files, or deletes files.
Python 3.10+; standard library only.
"""
from __future__ import annotations

import csv
import hashlib
import json
import os
import queue
import re
import shutil
import struct
import threading
import time
import urllib.error
import urllib.request
from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Any
import tkinter as tk
from tkinter import ttk, filedialog, messagebox, simpledialog

APP_NAME = "LoRA Organizer"
APP_VERSION = "1.0.0"
CIVITAI_BULK_URL = "https://civitai.com/api/v1/model-versions/by-hash"
MAX_HEADER_SIZE = 64 * 1024 * 1024
HASH_CHUNK_SIZE = 8 * 1024 * 1024

# These are canonical output labels. Edit aliases.json to add or change aliases.
DEFAULT_CONFIG = {
    "base_model_aliases": {
        "PonyXL": ["pony", "ponyxl", "pony diffusion", "pony diffusion xl"],
        "NoobAI": ["noobai", "noobai-xl", "noobai xl"],
        "Illustrious": ["illustrious", "illustrious-xl", "illustrious xl"],
        "SDXL": ["sdxl", "stable diffusion xl"],
        "SD 1.5": ["sd 1.5", "sd1.5", "stable diffusion 1.5", "sd-v1-5"],
        "Flux": ["flux", "flux.1", "flux.1-dev", "flux.1-schnell"],
        "SD 2.1": ["sd 2.1", "sd2.1", "stable diffusion 2.1"],
        "PixArt": ["pixart", "pixart-alpha", "pixart sigma"],
        "Kolors": ["kolors"],
        "HunyuanDiT": ["hunyuan dit", "hunyuan-dit"],
        "AuraFlow": ["auraflow"],
    },
    "checkpoint_aliases": {
        "animixy²": "Illustrious",
        "animixy2": "Illustrious"
    },
    "broad_families": ["SDXL", "SD 1.5", "SD 2.1"]
}

def app_data_dir() -> Path:
    root = os.environ.get("LOCALAPPDATA") or str(Path.home() / ".local" / "share")
    p = Path(root) / "LoraOrganizer"
    p.mkdir(parents=True, exist_ok=True)
    return p

DATA_DIR = app_data_dir()
CONFIG_PATH = DATA_DIR / "aliases.json"
CACHE_PATH = DATA_DIR / "civitai_cache.json"
HISTORY_PATH = DATA_DIR / "rename_history.json"

def load_json(path: Path, default: Any) -> Any:
    try:
        with path.open("r", encoding="utf-8") as f:
            return json.load(f)
    except (OSError, json.JSONDecodeError):
        return default

def save_json_atomic(path: Path, data: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with tmp.open("w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)
    tmp.replace(path)

def norm(s: str) -> str:
    s = str(s or "").casefold().replace("²", "2")
    s = re.sub(r"[_\-]+", " ", s)
    s = re.sub(r"[^a-z0-9.+ ]+", " ", s)
    return re.sub(r"\s+", " ", s).strip()

def read_safetensors_metadata(path: Path) -> dict[str, str]:
    """Read only the header; no tensor data is loaded."""
    with path.open("rb") as f:
        raw = f.read(8)
        if len(raw) != 8:
            raise ValueError("File is too small to be a safetensors file")
        header_len = struct.unpack("<Q", raw)[0]
        if header_len <= 0 or header_len > MAX_HEADER_SIZE:
            raise ValueError(f"Unreasonable safetensors header size: {header_len}")
        header = f.read(header_len)
        if len(header) != header_len:
            raise ValueError("Incomplete safetensors header")
    obj = json.loads(header.decode("utf-8").rstrip(" \t\r\n\0"))
    meta = obj.get("__metadata__", {})
    if not isinstance(meta, dict):
        return {}
    return {str(k): str(v) for k, v in meta.items() if isinstance(v, (str, int, float, bool))}

def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while True:
            block = f.read(HASH_CHUNK_SIZE)
            if not block:
                break
            h.update(block)
    return h.hexdigest().upper()

def alias_match(text: str, aliases: dict[str, list[str]]) -> str | None:
    hay = norm(text)
    if not hay:
        return None
    # Prefer the longest matching alias to avoid a short alias winning over a specific one.
    candidates = []
    for canonical, values in aliases.items():
        for value in values:
            needle = norm(value)
            if needle and (hay == needle or re.search(r"(?<![a-z0-9])" + re.escape(needle) + r"(?![a-z0-9])", hay)):
                candidates.append((len(needle), canonical))
    return max(candidates)[1] if candidates else None

def metadata_identification(meta: dict[str, str], config: dict) -> tuple[str | None, str, str]:
    base_aliases = config.get("base_model_aliases", {})
    checkpoint_aliases = {norm(k): v for k, v in config.get("checkpoint_aliases", {}).items()}

    # Known checkpoint names can resolve a specific family even when the metadata's
    # architecture field only says a broad family such as SDXL.
    checkpoint_fields = [
        "ss_sd_model_name", "ss_output_name", "modelspec.title",
        "ss_training_comment", "ss_base_model_version"
    ]
    for key in checkpoint_fields:
        value = meta.get(key, "")
        nvalue = norm(value)
        for alias, canonical in checkpoint_aliases.items():
            if alias and alias in nvalue:
                return canonical, f"Metadata checkpoint alias ({key})", value

    # These fields are the strongest base-family signals.
    strong_fields = [
        "ss_base_model_version", "base_model", "basemodel",
        "modelspec.architecture", "modelspec.implementation"
    ]
    found = []
    for key in strong_fields:
        value = meta.get(key, "")
        if value:
            canonical = alias_match(value, base_aliases)
            if canonical:
                found.append((key, canonical, value))

    if found:
        # Prefer a non-broad/specific result if more than one field is present.
        broad = set(config.get("broad_families", []))
        specific = [x for x in found if x[1] not in broad]
        key, canonical, value = (specific or found)[0]
        if canonical in broad:
            return canonical, f"Metadata broad family ({key}); verify", value
        return canonical, f"Metadata ({key})", value

    # Some tools write a generic architecture in non-standard keys. Only accept
    # exact canonical/alias matches in these secondary fields, not arbitrary text.
    for key in ("modelspec.architecture", "ss_sd_model_name"):
        value = meta.get(key, "")
        if value:
            canonical = alias_match(value, base_aliases)
            if canonical:
                return canonical, f"Metadata ({key})", value

    return None, "Metadata inconclusive", ""

def civitai_lookup_bulk(hashes: list[str]) -> dict[str, dict]:
    """Return SHA256 -> Civitai model-version response. Requests in chunks of <=100."""
    found: dict[str, dict] = {}
    for start in range(0, len(hashes), 100):
        batch = hashes[start:start + 100]
        body = json.dumps(batch).encode("utf-8")
        req = urllib.request.Request(
            CIVITAI_BULK_URL,
            data=body,
            headers={
                "Content-Type": "application/json",
                "Accept": "application/json",
                "User-Agent": f"{APP_NAME}/{APP_VERSION}"
            },
            method="POST"
        )
        last_error = None
        for attempt in range(4):
            try:
                with urllib.request.urlopen(req, timeout=45) as response:
                    payload = json.loads(response.read().decode("utf-8"))
                if not isinstance(payload, list):
                    raise ValueError("Unexpected Civitai response (expected a JSON array)")
                for version in payload:
                    if not isinstance(version, dict):
                        continue
                    # API model-version responses normally include hashes under files[].hashes.
                    candidates = []
                    for file_info in version.get("files", []) or []:
                        hashes_obj = file_info.get("hashes", {}) if isinstance(file_info, dict) else {}
                        if isinstance(hashes_obj, dict) and hashes_obj.get("SHA256"):
                            candidates.append(str(hashes_obj["SHA256"]).upper())
                    # Be tolerant of response variants.
                    top_hashes = version.get("hashes", {})
                    if isinstance(top_hashes, dict) and top_hashes.get("SHA256"):
                        candidates.append(str(top_hashes["SHA256"]).upper())
                    for digest in candidates:
                        if digest in batch:
                            found[digest] = version
                break
            except urllib.error.HTTPError as e:
                last_error = e
                if e.code == 429 or 500 <= e.code < 600:
                    retry_after = e.headers.get("Retry-After")
                    try:
                        delay = min(30, max(1, int(retry_after))) if retry_after else 2 ** attempt
                    except ValueError:
                        delay = 2 ** attempt
                    time.sleep(delay)
                    continue
                raise RuntimeError(f"Civitai API returned HTTP {e.code}: {e.reason}") from e
            except (urllib.error.URLError, TimeoutError, json.JSONDecodeError, ValueError) as e:
                last_error = e
                if attempt < 3:
                    time.sleep(2 ** attempt)
                    continue
                raise RuntimeError(f"Civitai lookup failed: {e}") from e
        else:
            raise RuntimeError(f"Civitai lookup failed: {last_error}")
    return found

def civitai_base(version: dict, config: dict) -> str | None:
    raw = str(version.get("baseModel") or "").strip()
    if not raw:
        return None
    aliases = config.get("base_model_aliases", {})
    match = alias_match(raw, aliases)
    return match or raw

def strip_existing_prefix(stem: str) -> str:
    return re.sub(r"^\[[^\]]+\]\s*", "", stem, count=1).strip()

@dataclass
class LoraRecord:
    path: str
    stem: str
    base_model: str = ""
    source: str = ""
    status: str = "Needs review"
    metadata_summary: str = ""
    sha256: str = ""
    civitai_model: str = ""
    civitai_version: str = ""
    civitai_url: str = ""
    error: str = ""
    selected: bool = True

    @property
    def file_path(self) -> Path:
        return Path(self.path)

    @property
    def folder(self) -> Path:
        return self.file_path.parent

    @property
    def clean_stem(self) -> str:
        return strip_existing_prefix(self.file_path.stem)

    def target_stem(self) -> str:
        return f"[{self.base_model}] {self.clean_stem}" if self.base_model else self.file_path.stem

    def group_paths(self) -> list[Path]:
        p = self.file_path
        result = [p]
        for ext in (".png", ".json"):
            candidate = p.with_name(p.stem + ext)
            if candidate.exists() and candidate.is_file():
                result.append(candidate)
        return result

class OrganizerApp:
    def __init__(self, root: tk.Tk):
        self.root = root
        self.root.title(f"{APP_NAME} {APP_VERSION}")
        self.root.geometry("1180x720")
        self.root.minsize(900, 560)
        self.config = load_json(CONFIG_PATH, DEFAULT_CONFIG.copy())
        self.cache = load_json(CACHE_PATH, {})
        self.records: list[LoraRecord] = []
        self.root_dir: Path | None = None
        self.events: queue.Queue = queue.Queue()
        self.busy = False
        self.last_rename_batch: list[dict] = []
        self._build_ui()
        self.root.after(150, self._poll_events)

    def _build_ui(self):
        outer = ttk.Frame(self.root, padding=10)
        outer.pack(fill="both", expand=True)

        top = ttk.Frame(outer)
        top.pack(fill="x")
        ttk.Label(top, text="LoRA folder:", font=("", 10, "bold")).pack(side="left")
        self.path_var = tk.StringVar()
        ttk.Entry(top, textvariable=self.path_var).pack(side="left", fill="x", expand=True, padx=8)
        self.browse_btn = ttk.Button(top, text="Browse…", command=self.choose_folder)
        self.browse_btn.pack(side="left")
        self.scan_btn = ttk.Button(top, text="Scan recursively", command=self.scan)
        self.scan_btn.pack(side="left", padx=(8, 0))

        controls = ttk.Frame(outer)
        controls.pack(fill="x", pady=(10, 6))
        self.civitai_var = tk.BooleanVar(value=True)
        ttk.Checkbutton(controls, text="Use Civitai fallback for missing / broad metadata", variable=self.civitai_var).pack(side="left")
        self.progress = ttk.Progressbar(controls, mode="indeterminate", length=180)
        self.progress.pack(side="right", padx=(8, 0))
        self.status_var = tk.StringVar(value="Choose your LoRA root folder to begin.")
        ttk.Label(outer, textvariable=self.status_var).pack(anchor="w", pady=(0, 6))

        columns = ("base", "source", "status", "name", "folder")
        self.tree = ttk.Treeview(outer, columns=columns, show="headings", selectmode="extended")
        self.tree.heading("base", text="Detected base model")
        self.tree.heading("source", text="Source")
        self.tree.heading("status", text="Status")
        self.tree.heading("name", text="LoRA filename")
        self.tree.heading("folder", text="Folder")
        self.tree.column("base", width=145, stretch=False)
        self.tree.column("source", width=190, stretch=False)
        self.tree.column("status", width=145, stretch=False)
        self.tree.column("name", width=250)
        self.tree.column("folder", width=390)
        yscroll = ttk.Scrollbar(outer, orient="vertical", command=self.tree.yview)
        xscroll = ttk.Scrollbar(outer, orient="horizontal", command=self.tree.xview)
        self.tree.configure(yscrollcommand=yscroll.set, xscrollcommand=xscroll.set)
        self.tree.pack(fill="both", expand=True, side="top")
        xscroll.pack(fill="x")
        yscroll.place(in_=self.tree, relx=1.0, rely=0, relheight=1.0, anchor="ne")

        actions = ttk.Frame(outer)
        actions.pack(fill="x", pady=(10, 0))
        self.edit_btn = ttk.Button(actions, text="Set base model for selected…", command=self.edit_selected)
        self.edit_btn.pack(side="left")
        self.alias_btn = ttk.Button(actions, text="Edit aliases.json", command=self.open_aliases)
        self.alias_btn.pack(side="left", padx=6)
        self.export_btn = ttk.Button(actions, text="Export CSV", command=self.export_csv)
        self.export_btn.pack(side="left")
        self.undo_btn = ttk.Button(actions, text="Undo last rename", command=self.undo)
        self.undo_btn.pack(side="left", padx=6)
        self.rename_btn = ttk.Button(actions, text="Apply renaming…", command=self.apply_renames)
        self.rename_btn.pack(side="right")

        footer = ttk.Label(
            outer,
            text="Safety: preview first. Files are never deleted or overwritten; folders are never moved.",
            foreground="#666"
        )
        footer.pack(anchor="w", pady=(8, 0))

    def choose_folder(self):
        chosen = filedialog.askdirectory(title="Select your LoRA root folder")
        if chosen:
            self.path_var.set(chosen)

    def set_busy(self, busy: bool, text: str):
        self.busy = busy
        self.status_var.set(text)
        if busy:
            self.progress.start(12)
        else:
            self.progress.stop()
        state = "disabled" if busy else "normal"
        for widget in (self.browse_btn, self.scan_btn, self.edit_btn, self.alias_btn, self.export_btn, self.undo_btn, self.rename_btn):
            widget.configure(state=state)

    def scan(self):
        if self.busy:
            return
        raw = self.path_var.get().strip()
        if not raw or not Path(raw).is_dir():
            messagebox.showerror(APP_NAME, "Please select an existing LoRA folder.")
            return
        self.root_dir = Path(raw).resolve()
        self.records = []
        self.tree.delete(*self.tree.get_children())
        self.set_busy(True, "Scanning recursively and reading metadata…")
        threading.Thread(target=self._scan_worker, daemon=True).start()

    def _scan_worker(self):
        try:
            files = sorted(p for p in self.root_dir.rglob("*.safetensors") if p.is_file())
            records = []
            unresolved = []
            for index, path in enumerate(files, 1):
                try:
                    meta = read_safetensors_metadata(path)
                    base, source, summary = metadata_identification(meta, self.config)
                    # Explicit per-file corrections always win and survive future scans.
                    manual = self.cache.get(str(path), {}).get("manual_base")
                    if manual:
                        base, source, summary = manual, "Manual correction", "Saved per-file override"
                    broad = base in set(self.config.get("broad_families", []))
                    record = LoraRecord(
                        path=str(path), stem=path.stem, base_model=base or "",
                        source=source, status=("Broad / verify" if broad else ("Identified" if base else "Needs review")),
                        metadata_summary=summary
                    )
                except Exception as e:
                    record = LoraRecord(path=str(path), stem=path.stem, source="Metadata error",
                                        status="Needs review", error=str(e))
                records.append(record)
                if not record.base_model or record.status == "Broad / verify":
                    unresolved.append(record)
                if index % 20 == 0:
                    self.events.put(("status", f"Scanned {index}/{len(files)} LoRAs…"))
            self.events.put(("records", records))
            if self.civitai_var.get() and unresolved:
                self.events.put(("status", f"Hashing {len(unresolved)} unresolved / broad LoRAs for Civitai…"))
                pending = []
                for i, record in enumerate(unresolved, 1):
                    try:
                        digest = self.cache.get(record.path, {}).get("sha256")
                        stat = Path(record.path).stat()
                        cached = self.cache.get(record.path, {})
                        if not digest or cached.get("size") != stat.st_size or cached.get("mtime") != stat.st_mtime:
                            digest = sha256_file(Path(record.path))
                            self.cache[record.path] = {"sha256": digest, "size": stat.st_size, "mtime": stat.st_mtime}
                        record.sha256 = digest
                        cached_base = self.cache.get(record.path, {}).get("civitai_base")
                        if cached_base:
                            record.base_model = cached_base
                            record.source = "Civitai cache"
                            record.status = "Identified"
                        else:
                            pending.append(record)
                    except Exception as e:
                        record.error = f"Hash error: {e}"
                    if i % 10 == 0:
                        self.events.put(("status", f"Hashed {i}/{len(unresolved)}…"))
                save_json_atomic(CACHE_PATH, self.cache)
                if pending:
                    self.events.put(("status", f"Looking up {len(pending)} hashes on Civitai…"))
                    hashes = [r.sha256 for r in pending if r.sha256]
                    if hashes:
                        try:
                            matches = civitai_lookup_bulk(hashes)
                            for record in pending:
                                version = matches.get(record.sha256)
                                if version:
                                    base = civitai_base(version, self.config)
                                    if base:
                                        record.base_model = base
                                        record.source = "Civitai API"
                                        record.status = "Identified"
                                        record.civitai_model = str(version.get("modelName") or "")
                                        record.civitai_version = str(version.get("name") or "")
                                        mid = version.get("modelId")
                                        vid = version.get("id")
                                        record.civitai_url = f"https://civitai.com/models/{mid}?modelVersionId={vid}" if mid and vid else ""
                                        self.cache[record.path]["civitai_base"] = base
                                        self.cache[record.path]["civitai_model"] = record.civitai_model
                                        self.cache[record.path]["civitai_version"] = record.civitai_version
                                    else:
                                        record.status = "Needs review"
                                        record.source = "Civitai (no baseModel)"
                                else:
                                    # Keep a broad metadata result as a suggestion, but do not
                                    # claim that the specific base family has been verified.
                                    if record.base_model:
                                        record.status = "Broad / verify"
                                    else:
                                        record.status = "Not found on Civitai"
                                        record.source = "No match"
                            save_json_atomic(CACHE_PATH, self.cache)
                        except Exception as e:
                            for record in pending:
                                if not record.base_model:
                                    record.status = "API error"
                                record.error = str(e)
            self.events.put(("records", records))
            self.events.put(("done", f"Finished: {len(records)} LoRAs scanned."))
        except Exception as e:
            self.events.put(("fatal", str(e)))

    def _poll_events(self):
        try:
            while True:
                event = self.events.get_nowait()
                kind = event[0]
                if kind == "status":
                    self.status_var.set(event[1])
                elif kind == "records":
                    self.records = event[1]
                    self.refresh_tree()
                elif kind == "done":
                    self.set_busy(False, event[1])
                elif kind == "fatal":
                    self.set_busy(False, "Scan failed.")
                    messagebox.showerror(APP_NAME, event[1])
        except queue.Empty:
            pass
        self.root.after(150, self._poll_events)

    def refresh_tree(self):
        self.tree.delete(*self.tree.get_children())
        for idx, record in enumerate(self.records):
            rel = str(Path(record.path).parent)
            if self.root_dir:
                try:
                    rel = str(Path(record.path).parent.relative_to(self.root_dir)) or "."
                except ValueError:
                    pass
            values = (
                record.base_model or "—", record.source or "—", record.status,
                Path(record.path).name, rel
            )
            tag = "good" if record.base_model and record.status == "Identified" else "warn"
            self.tree.insert("", "end", iid=str(idx), values=values, tags=(tag,))
        self.tree.tag_configure("good", foreground="#16803c")
        self.tree.tag_configure("warn", foreground="#a15c00")

    def selected_records(self) -> list[LoraRecord]:
        indices = []
        for item in self.tree.selection():
            try:
                indices.append(int(item))
            except ValueError:
                pass
        return [self.records[i] for i in indices if 0 <= i < len(self.records)]

    def edit_selected(self):
        selected = self.selected_records()
        if not selected:
            messagebox.showinfo(APP_NAME, "Select one or more LoRAs first.")
            return
        current = selected[0].base_model
        value = simpledialog.askstring(
            "Set base model",
            "Enter the canonical base-model label (e.g. PonyXL, NoobAI, Illustrious, SDXL):",
            initialvalue=current
        )
        if value is None:
            return
        value = value.strip()
        if not value:
            messagebox.showwarning(APP_NAME, "The base-model label cannot be empty.")
            return
        for record in selected:
            record.base_model = value
            record.source = "Manual"
            record.status = "Identified"
            # Persist the manual correction for this exact file path.
            entry = self.cache.setdefault(record.path, {})
            entry["manual_base"] = value
            if record.sha256:
                entry["sha256"] = record.sha256
        save_json_atomic(CACHE_PATH, self.cache)
        self.refresh_tree()

    def open_aliases(self):
        if not CONFIG_PATH.exists():
            save_json_atomic(CONFIG_PATH, self.config)
        try:
            os.startfile(str(CONFIG_PATH))
        except AttributeError:
            messagebox.showinfo(APP_NAME, f"Edit this file with a text editor:\n{CONFIG_PATH}")
        except OSError as e:
            messagebox.showerror(APP_NAME, str(e))

    def export_csv(self):
        if not self.records:
            messagebox.showinfo(APP_NAME, "Scan a folder first.")
            return
        path = filedialog.asksaveasfilename(
            title="Export scan report", defaultextension=".csv",
            filetypes=[("CSV files", "*.csv")], initialfile="lora_organizer_report.csv"
        )
        if not path:
            return
        with open(path, "w", newline="", encoding="utf-8-sig") as f:
            writer = csv.writer(f)
            writer.writerow(["path", "filename", "base_model", "source", "status",
                             "sha256", "civitai_model", "civitai_version", "civitai_url", "error"])
            for r in self.records:
                writer.writerow([r.path, Path(r.path).name, r.base_model, r.source, r.status,
                                 r.sha256, r.civitai_model, r.civitai_version, r.civitai_url, r.error])
        messagebox.showinfo(APP_NAME, f"CSV report saved:\n{path}")

    def build_rename_plan(self) -> tuple[list[tuple[LoraRecord, list[tuple[Path, Path]]]], list[str]]:
        plan = []
        issues = []
        claimed_targets: dict[str, Path] = {}
        for record in self.records:
            if not record.base_model:
                continue
            source_group = record.group_paths()
            target_stem = record.target_stem()
            moves = []
            for source in source_group:
                target = source.with_name(target_stem + source.suffix)
                moves.append((source, target))
            for source, target in moves:
                key = str(target).casefold()
                if key in claimed_targets and claimed_targets[key] != source:
                    issues.append(f"Two files target the same destination: {target}")
                else:
                    claimed_targets[key] = source
                if target.exists() and target.resolve() != source.resolve():
                    # Existing targets are only safe if they are themselves part of this
                    # same planned rename set (e.g. a two-step prefix change).
                    all_sources = {str(s.resolve()).casefold() for r in self.records if r.base_model for s in r.group_paths()}
                    if str(target.resolve()).casefold() not in all_sources:
                        issues.append(f"Destination already exists: {target}")
            plan.append((record, moves))
        return plan, sorted(set(issues))

    def apply_renames(self):
        if not self.records:
            messagebox.showinfo(APP_NAME, "Scan a folder first.")
            return
        plan, issues = self.build_rename_plan()
        if not plan:
            messagebox.showinfo(APP_NAME, "No LoRAs have an identified base model.")
            return
        changes = [(r, s, t) for r, moves in plan for s, t in moves if s != t]
        if issues:
            messagebox.showerror(APP_NAME, "Renaming blocked because of conflicts:\n\n" + "\n".join(issues[:30]))
            return
        if not changes:
            messagebox.showinfo(APP_NAME, "All identified files already have the requested prefixes.")
            return
        preview_lines = []
        for record, source, target in changes[:30]:
            preview_lines.append(f"{source.name}  →  {target.name}")
        if len(changes) > 30:
            preview_lines.append(f"… and {len(changes)-30} more file changes")
        ok = messagebox.askyesno(
            "Confirm renaming",
            f"About to rename {len(changes)} files belonging to {len(plan)} LoRAs.\n"
            "Folders will not change. Existing files will not be overwritten.\n\n"
            + "\n".join(preview_lines) + "\n\nProceed?"
        )
        if not ok:
            return
        # Two-phase rename through unique temporary names prevents collisions during
        # prefix changes and makes rollback possible if a later move fails.
        staged = []
        completed = []
        try:
            for _, source, target in changes:
                temp = source.with_name(source.name + f".loraorg_tmp_{os.getpid()}_{len(staged)}")
                if temp.exists():
                    raise FileExistsError(f"Temporary path already exists: {temp}")
                source.rename(temp)
                staged.append((source, temp, target))
            for source, temp, target in staged:
                if target.exists():
                    raise FileExistsError(f"Destination appeared during rename: {target}")
                temp.rename(target)
                completed.append((source, target))
        except Exception as e:
            # Best-effort rollback, never overwrite a path that appeared meanwhile.
            for source, temp, target in reversed(staged):
                current = target if target.exists() else temp if temp.exists() else None
                if current and not source.exists():
                    try:
                        current.rename(source)
                    except OSError:
                        pass
            messagebox.showerror(APP_NAME, f"Renaming stopped and rollback was attempted:\n{e}")
            return

        self.last_rename_batch = [{"old": str(a), "new": str(b)} for a, b in completed]
        history = load_json(HISTORY_PATH, [])
        history.append({"root": str(self.root_dir), "timestamp": time.time(), "moves": self.last_rename_batch})
        save_json_atomic(HISTORY_PATH, history)
        # Update record paths for the current view.
        for record in self.records:
            mapping = {str(a): str(b) for a, b in completed}
            if record.path in mapping:
                record.path = mapping[record.path]
                record.stem = Path(record.path).stem
        self.refresh_tree()
        messagebox.showinfo(APP_NAME, f"Successfully renamed {len(completed)} files.")

    def undo(self):
        history = load_json(HISTORY_PATH, [])
        if not history:
            messagebox.showinfo(APP_NAME, "There is no recorded rename operation to undo.")
            return
        batch = history[-1]
        moves = batch.get("moves", [])
        if not moves:
            messagebox.showinfo(APP_NAME, "The last history entry contains no changes.")
            return
        if not messagebox.askyesno(APP_NAME, f"Undo the last operation ({len(moves)} files)?"):
            return
        # First validate the whole operation.
        for move in moves:
            old, new = Path(move["old"]), Path(move["new"])
            if not new.exists():
                messagebox.showerror(APP_NAME, f"Cannot undo: renamed file is missing:\n{new}")
                return
            if old.exists():
                messagebox.showerror(APP_NAME, f"Cannot undo: original path is occupied:\n{old}")
                return
        staged = []
        try:
            for index, move in enumerate(moves):
                old, new = Path(move["old"]), Path(move["new"])
                temp = new.with_name(new.name + f".loraorg_undo_{os.getpid()}_{index}")
                new.rename(temp)
                staged.append((old, new, temp))
            for old, new, temp in staged:
                if old.exists():
                    raise FileExistsError(f"Original path became occupied: {old}")
                temp.rename(old)
        except Exception as e:
            for old, new, temp in reversed(staged):
                current = old if old.exists() else temp if temp.exists() else None
                if current and not new.exists():
                    try:
                        current.rename(new)
                    except OSError:
                        pass
            messagebox.showerror(APP_NAME, f"Undo failed; rollback was attempted:\n{e}")
            return
        history.pop()
        save_json_atomic(HISTORY_PATH, history)
        # Rescan current library to refresh the file paths and metadata.
        if self.root_dir and self.root_dir.exists():
            self.scan()
        messagebox.showinfo(APP_NAME, "Last rename operation was undone.")

def main():
    if not CONFIG_PATH.exists():
        save_json_atomic(CONFIG_PATH, DEFAULT_CONFIG)
    root = tk.Tk()
    try:
        style = ttk.Style()
        if "vista" in style.theme_names():
            style.theme_use("vista")
    except Exception:
        pass
    OrganizerApp(root)
    root.mainloop()

if __name__ == "__main__":
    main()
