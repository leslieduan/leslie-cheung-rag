# Installation Guide

## Why uv?

This project recommends using **[uv](https://github.com/astral-sh/uv)** - a fast Python package installer written in Rust.

**Benefits:**
- ⚡ **10-100x faster** than pip
- 🔒 Deterministic installs
- 🎯 Better dependency resolution
- 💾 Automatic caching
- 🚀 Compatible with pip

## Quick Start

### Install uv

**macOS/Linux:**
```bash
curl -LsSf https://astral.sh/uv/install.sh | sh
```

**Windows:**
```powershell
powershell -c "irm https://astral.sh/uv/install.ps1 | iex"
```

**Or with pip:**
```bash
pip install uv
```

### Setup Project

```bash
# 1. Clone the repository
git clone <your-repo-url>
cd all-minilm-l6-v2

# 2. Create virtual environment
uv venv

# 3. Activate virtual environment
source .venv/bin/activate  # macOS/Linux
# or
.venv\Scripts\activate     # Windows

# 4. Install package with CLI commands
uv pip install -e .

# Done! Test it:
semantic-index --help
```

## Installation Options

### Option 1: Basic Dependencies (Recommended)

Install only what's needed to run the project:

```bash
uv pip install -r requirements.txt
```

**Installs:**
- sentence-transformers
- numpy

### Option 2: Editable Install

Install the project as an editable package:

```bash
uv pip install -e .
```

**Benefits:**
- Can import from anywhere: `from semantic_search import DocumentIndexer`
- Changes to source code are immediately available
- No need to reinstall after editing

### Option 3: With MCP Server Support

Add MCP server for agentic RAG:

```bash
uv pip install -e ".[mcp]"
```

**Adds:**
- mcp package for Claude Desktop integration

### Option 4: Development Install

Install everything including development tools:

```bash
uv pip install -e ".[dev]"
```

**Adds:**
- pytest (testing)
- black (code formatting)
- isort (import sorting)
- mypy (type checking)
- pre-commit (git hooks)

### Option 5: Everything

```bash
uv pip install -e ".[mcp,dev]"
```

## Using pip Instead

If you prefer pip over uv:

```bash
# Create venv
python -m venv .venv
source .venv/bin/activate

# Install dependencies
pip install -r requirements.txt

# Or install as package
pip install -e .
```

## Verify Installation

```bash
# Check if dependencies are installed
uv pip list

# Test CLI commands
semantic-index --help
semantic-search --help

# Test full workflow
python scripts/wiki_text_process.py  # Fetch Wikipedia article
semantic-index                       # Index the article
semantic-search                      # Search interactively
```

## Common Issues

### uv not found
```bash
# Make sure uv is in PATH
echo $PATH | grep uv

# Or use full path
~/.cargo/bin/uv pip install -r requirements.txt
```

### Virtual environment not activated
```bash
# You should see (.venv) in your prompt
# If not, activate it:
source .venv/bin/activate
```

### Permission errors
```bash
# Don't use sudo with uv or pip
# Use virtual environment instead
uv venv
source .venv/bin/activate
```

### Module not found after install
```bash
# Make sure you're in the right directory
pwd  # Should show .../all-minilm-l6-v2

# Make sure venv is activated
which python  # Should show .../all-minilm-l6-v2/.venv/bin/python

# Reinstall if needed
uv pip install --force-reinstall -r requirements.txt
```

## Updating Dependencies

### Update all packages
```bash
uv pip install --upgrade -r requirements.txt
```

### Update specific package
```bash
uv pip install --upgrade sentence-transformers
```

### Sync with lockfile (future)
```bash
# When uv.lock exists
uv pip sync uv.lock
```

## Uninstallation

```bash
# Just delete the virtual environment
rm -rf .venv

# Or deactivate and recreate
deactivate
rm -rf .venv
uv venv
source .venv/bin/activate
uv pip install -r requirements.txt
```

## Performance Comparison

**Installing sentence-transformers:**

| Tool | Time |
|------|------|
| pip | ~2-3 minutes |
| uv | ~10-20 seconds ⚡ |

**Why is uv faster?**
- Written in Rust (compiled, not Python)
- Parallel downloads
- Smart caching
- Better dependency resolution algorithm

## Next Steps

After installation:
1. Read [Quick Start](../README.md#quick-start)
2. Try [indexing a document](../README.md#quick-start)
3. Set up [Claude Desktop integration](CLAUDE_DESKTOP_SETUP.md) for agentic RAG
4. Learn about [RAG grounding strategies](RAG_GUIDE.md)
