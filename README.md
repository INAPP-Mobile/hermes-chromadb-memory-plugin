# Hermes ChromaDB Memory Plugin

Hermes Agent plugin that adds semantic, persistent memory via **[ChromaDB v2](https://docs.trychroma.com)**.

## What it does

- Stores every session's conversation memory in a ChromaDB vector collection.
- Enables similarity search so Hermes can retrieve relevant past context on demand.
- Persists memory across session restarts and reboots (when the ChromaDB server is running).

## Install

```bash
# Clone this plugin into your local plugins directory
cp -r hermes-chromadb-memory-plugin ~/.hermes/plugins/chromadb
```

Or add a symbolic link:

```bash
ln -sf /path/to/hermes-chromadb-memory-plugin ~/.hermes/plugins/chromadb
```

## Configuration

The plugin reads its settings from environment variables or `~/.chromadb.json` (when Hermes is running). The key variables are:

| Env var           | Default                          | Description                               |
| ----------------- | -------------------------------- | ----------------------------------------- |
| CHROMADB_URL      | http://localhost:8000            | ChromaDB server base URL                  |
| OLLAMA_URL        | http://localhost:11434           | Ollama server URL for embeddings          |
| OLLAMA_MODEL      | nomic-embed-text                 | Model used to generate text embeddings    |

## How it works

- On session start, the plugin connects to the configured ChromaDB instance.
- Each user/conversation is given its own collection so data does not conflict.
- After each turn (or at session end), newly observed memory entries are upserted into the collection via the ChromaDB HTTP API.
- Search calls perform a nearest-neighbor query and return the top-k results as context.

## License

MIT
