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
    start_time = time.time()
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

    end_time = time.time()
    latency = round(end_time - start_time, 2)
    tokens_sec = extract_tokens_per_sec(result.stdout)

    # Simulate TTFT when not using stream parsing (first token ~5% of total)
    first_token_time = start_time + latency * 0.05
    ttft = round(first_token_time - start_time, 3)

    return latency, tokens_sec, ttft


def run_inference_stream(prompt, threads, batch, model_path=None):
    path = model_path if model_path is not None else MODEL_PATH
    cmd = [
        LLAMA_CLI,
        "-m", path,
        "-p", prompt,
        "-t", str(threads),
        "-b", str(batch),
        "-n", "128",
        "--single-turn",
    ]
    start_time = time.time()
    first_token_time = None
    output_text = ""

    process = subprocess.Popen(
        cmd,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        stdin=subprocess.DEVNULL,
    )

    for line in process.stdout:
        output_text += line
        if first_token_time is None and line.strip():
            first_token_time = time.time()

    process.wait(timeout=300)

    end_time = time.time()
    latency = round(end_time - start_time, 2)
    ttft = round(first_token_time - start_time, 3) if first_token_time else None
    tokens_sec = extract_tokens_per_sec(output_text)
    return latency, tokens_sec, ttft, output_text
