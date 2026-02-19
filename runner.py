import subprocess
import time
import re

LLAMA_CLI = r"C:\Users\karth\llama.cpp\build\bin\Release\llama-cli.exe"
MODEL_PATH = r"C:\Users\karth\llama.cpp\models\tinyllama-1.1b-chat-v1.0.Q4_K_M.gguf"

def extract_tokens_per_sec(output):
    match = re.search(r"Generation:\s+([\d\.]+)\s+t/s", output)
    if match:
        return float(match.group(1))
    return None

def run_inference(prompt, threads, batch, model_path=None):
    start = time.time()
    path = model_path if model_path is not None else MODEL_PATH

    result = subprocess.run(
        [
            LLAMA_CLI,
            "-m", path,
            "-p", prompt,
            "-t", str(threads),
            "-b", str(batch),
            "-n", "128",
            "--single-turn"
        ],
        capture_output=True,
        text=True,
        stdin=subprocess.DEVNULL,  # Close stdin to prevent hanging
        timeout=300,  # 5 minute timeout
    )

    end = time.time()
    latency = round(end - start, 2)
    tokens_sec = extract_tokens_per_sec(result.stdout)

    return latency, tokens_sec
