# Setup & Fixes Documentation

This document outlines all issues encountered and fixes applied to get the project running.

## Issues Fixed

### 1. **Missing .gitignore**
**Issue:** Repository had no `.gitignore`, risking accidental commits of temporary files.

**Fix:** Created `.gitignore` with patterns for:
- Python caches (`__pycache__/`, `*.pyc`, `*.pyo`)
- Virtual environments (`venv/`, `pretrain/venv/`)
- Jupyter notebooks (`.ipynb_checkpoints`)
- ML artifacts (`/data/`, `/output/`, `*.log`)
- Editor files (`.vscode/`)

**File:** `.gitignore`

---

### 2. **Missing Hugging Face Hub Package**
**Issue:** `huggingface_hub` wasn't installed despite being in requirements.

**Fix:** Upgraded the package to the latest version:
```bash
pip install -U huggingface_hub
```
**Result:** Version `1.5.0` installed with all dependencies.

---

### 3. **CLI Command Not Found**
**Issue:** `huggingface-cli --help` failed with "command not found (127)"

**Root Cause:** 
- `~/.local/bin` was not in the `PATH`
- The actual CLI command is `hf`, not `huggingface-cli`

**Fix:** Added local bin to PATH:
```bash
export PATH="$HOME/.local/bin:$PATH"
```

**Result:** `hf --help` now works correctly.

---

### 4. **Hugging Face Authentication**
**Issue:** Cannot interact with Hub without authentication.

**Fix:** Logged in using token via CLI:
```bash
hf auth login --token <your_hf_token>
```

**Result:** 
- Token saved to `~/.cache/huggingface/token`
- Active token: `pretrain` (fineGrained permissions)
- Ready for downloads and uploads

---

### 5. **Disk Space Critical (100% Full)**
**Issue:** 
- Disk usage: 32GB / 32GB (100% full)
- Git operations failing: `fatal: sha1 file write error. Out of diskspace`
- `pip install` failing with `OSError: [Errno 28] No space left on device`

**Root Cause:** The virtualenv in `pretrain/venv/` consumed 7.4GB:
- `torch`: 1.8GB
- `nvidia/cuda` libraries: 4.3GB
- Other packages: ~1.1GB

**Fix:** Deleted the virtualenv:
```bash
rm -rf pretrain/venv
```

**Result:** 
- Disk freed: 7.4GB
- Available space: 7.3GB (76% usage)
- Git operations now working

---

### 6. **Git Tracking Deleted Files**
**Issue:** Git error:
```
fatal: pathspec 'pretrain/venv/bin/Activate.ps1' did not match any files
```

**Root Cause:** Git's index held stale references to deleted venv files.

**Fix:** 
1. Cleaned git's cache: `git clean -fd pretrain/venv`
2. Reset index: `git reset HEAD pretrain/venv`
3. Ensured `.gitignore` includes explicit venv patterns

**Result:** 
- Git status clean
- Only 3 untracked items remaining (expected):
  - `.gitignore`
  - `pretrain/`
  - `trainingllm.sh`

---

## Current Project State

✅ **Ready to Develop:**
- Git repository functional
- Hugging Face Hub authenticated
- Disk space available
- `.gitignore` configured
- Python environment clean

### Next Steps

1. **Create fresh virtualenv** (optional):
   ```bash
   cd pretrain
   python -m venv venv
   source venv/bin/activate
   ```

2. **Install dependencies**:
   ```bash
   pip install -r requirements.txt
   ```

3. **Run training**:
   ```bash
   python train.py
   ```

### Key Files
- [`train.py`](pretrain/train.py) - Main training script (Gemma-2B DAPT)
- [`requirements.txt`](pretrain/requirements.txt) - Dependencies
- [`trainingllm.sh`](trainingllm.sh) - Shell script wrapper
- [`data/company_data/`](pretrain/data/company_data/) - Training corpus (5 text files)

---

## Environment Info
- **OS:** Ubuntu 24.04.3 LTS
- **Python:** 3.12.1
- **Container:** Dev container with 32GB disk
- **GPU:** Available (CUDA 12.1 support in requirements)

