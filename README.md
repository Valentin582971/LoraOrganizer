# LoRA Organizer

A small Windows desktop utility to identify and prefix LoRA files by their **base model family**.

## Requirements

- Windows 10/11
- Python 3.10 or newer
- Tkinter (included with the standard Windows Python installer)
- Internet connection only if you enable the Civitai fallback

No Forge, ComfyUI, PyTorch, `safetensors`, or third-party Python packages are required.

## Run

1. Install Python from https://www.python.org/downloads/windows/
   - During installation, enable **Add Python to PATH**.
   - Make sure Tcl/Tk is included (it is enabled in the standard installer).
2. Double-click `run_windows.bat`, or run:
   ```powershell
   py lora_organizer.py
   ```
3. Select the root folder containing your LoRAs.
4. Click **Scan recursively**.
5. Review the detected base models. Select rows and use **Set base model for selected…** to correct uncertain results.
6. Click **Apply renaming…** and review the confirmation preview.

## Identification rules

1. Reads the safetensors header's `__metadata__` without loading tensor weights.
2. Uses explicit base-model metadata first.
3. Recognizes configured checkpoint aliases (for example, Animixy² -> Illustrious).
4. If metadata is absent, broad, or inconclusive, optionally hashes the file and uses Civitai's public bulk SHA256 endpoint.
5. Unresolved files remain unprefixed until manually corrected.

Folder names are **never** used as identification evidence.

The Civitai API is queried in batches of up to 100 SHA256 hashes. Only files that need fallback identification are hashed/looked up. Hashes are cached and reused when file size and modification time are unchanged.

## Renaming behaviour

For each `.safetensors` file, the app looks for same-folder, same-stem `.png` and `.json` files and renames them as a group:

- `[Illustrious] character.safetensors`
- `[Illustrious] character.png`
- `[Illustrious] character.json`

The original stem is preserved, except that an existing leading `[old prefix] ` is replaced by the newly identified prefix. Directory structure is unchanged.

A destination collision blocks the operation. The app does not overwrite or delete files. A two-phase temporary rename is used to reduce the risk of collisions during a batch operation. An undo record is saved for the last operation.

## Configuration and local data

The first launch creates:

`%LOCALAPPDATA%\\LoraOrganizer\\aliases.json`

Edit this file to add base-model aliases and checkpoint aliases. For example:

```json
{
  "base_model_aliases": {
    "Illustrious": ["illustrious", "illustrious-xl"],
    "PonyXL": ["pony", "ponyxl"]
  },
  "checkpoint_aliases": {
    "animixy²": "Illustrious",
    "animixy2": "Illustrious"
  },
  "broad_families": ["SDXL", "SD 1.5", "SD 2.1"]
}
```

The app stores its Civitai hash cache and rename history in the same application-data folder, not in your LoRA library.

## Important limitations

- Safetensors metadata is optional and its fields are not standardized. A file can have no useful metadata.
- Civitai can only identify a file if its exact SHA256 is indexed. Re-saved or modified files may not match.
- Civitai bulk responses may omit unmatched hashes. Unmatched files are left for manual review.
- A generic family such as SDXL is not automatically treated as a specific SDXL-derived family. The app queries Civitai before using a broad family as a final suggestion.
- The default checkpoint alias for Animixy² is an explicit user-provided rule, not a general inference from its name.
- The first version does not move LoRAs into base-model directories. It only adds prefixes and preserves all folders.

## Safety recommendation

Test on a copied sample folder first. The app has collision checks and undo support, but keeping a backup before a large rename is still recommended.

This tool was coded by AI, be carefull while using it.