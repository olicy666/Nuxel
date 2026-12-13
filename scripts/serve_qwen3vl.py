"""Minimal OpenAI-compatible HTTP server for local Qwen/Qwen3-VL-4B-Instruct (text + base64 PNG)."""

from __future__ import annotations

import argparse
import base64
import io
import json
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import torch
from PIL import Image
from transformers import AutoProcessor, Qwen3VLForConditionalGeneration


def _decode_data_url(url: str) -> Image.Image:
    if "," in url:
        url = url.split(",", 1)[1]
    raw = base64.b64decode(url)
    return Image.open(io.BytesIO(raw)).convert("RGB")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-path", required=True)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8192)
    args = parser.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    processor = AutoProcessor.from_pretrained(args.model_path, local_files_only=True)
    model = Qwen3VLForConditionalGeneration.from_pretrained(
        args.model_path,
        dtype=torch.bfloat16,
        device_map=device,
        local_files_only=True,
    )
    model.eval()
    print(f"Serving {args.model_path} on http://{args.host}:{args.port}/v1 ({device})", flush=True)

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, fmt, *a):
            return

        def do_POST(self):
            length = int(self.headers.get("Content-Length", "0"))
            body = json.loads(self.rfile.read(length).decode("utf-8"))
            messages = body.get("messages", [])
            max_tokens = int(body.get("max_tokens", 768))

            qwen_msgs = []
            images = []
            for m in messages:
                role = m.get("role", "user")
                content = m.get("content", "")
                if isinstance(content, list):
                    parts = []
                    for item in content:
                        if item.get("type") == "text":
                            parts.append({"type": "text", "text": item.get("text", "")})
                        elif item.get("type") == "image_url":
                            img = _decode_data_url(item["image_url"]["url"])
                            images.append(img)
                            parts.append({"type": "image", "image": img})
                    qwen_msgs.append({"role": role, "content": parts})
                else:
                    qwen_msgs.append({"role": role, "content": [{"type": "text", "text": str(content)}]})

            prompt_text = processor.apply_chat_template(qwen_msgs, tokenize=False, add_generation_prompt=True)
            inputs = processor(
                text=[prompt_text],
                images=images if images else None,
                return_tensors="pt",
                padding=True,
            ).to(device)
            with torch.no_grad():
                out = model.generate(
                    **inputs,
                    max_new_tokens=max_tokens,
                    do_sample=False,
                    pad_token_id=processor.tokenizer.eos_token_id,
                )
            gen = processor.tokenizer.decode(out[0][inputs["input_ids"].shape[1]:], skip_special_tokens=True)
            resp = {
                "id": "chatcmpl-local",
                "object": "chat.completion",
                "choices": [{"index": 0, "message": {"role": "assistant", "content": gen}, "finish_reason": "stop"}],
            }
            payload = json.dumps(resp).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(payload)))
            self.end_headers()
            self.wfile.write(payload)

    ThreadingHTTPServer((args.host, args.port), Handler).serve_forever()


if __name__ == "__main__":
    main()
