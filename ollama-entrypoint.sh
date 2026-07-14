#!/bin/sh
# Start ollama server in background
ollama serve &
SERVER_PID=$!

# Wait until the server is accepting connections
echo "Waiting for Ollama to be ready..."
until ollama list > /dev/null 2>&1; do
  sleep 1
done

# Pull model only if not already present
if ! ollama list | grep -q "${MODEL:-qwen3:4b}"; then
  echo "Pulling model ${MODEL:-qwen3:4b}..."
  ollama pull "${MODEL:-qwen3:4b}"
else
  echo "Model ${MODEL:-qwen3:4b} already present, skipping pull."
fi

# Hand control back to the server process
wait $SERVER_PID
