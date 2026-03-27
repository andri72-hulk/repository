#!/usr/bin/env python3
"""Generate images using Google's Gemini API with image generation capabilities."""

import argparse
import base64
import json
import sys
from pathlib import Path
from urllib import request as urllib_request


ASPECT_RATIO_OPTIONS = [
    "1:1", "3:4", "4:3", "9:16", "16:9",
]

# Models that support image generation
IMAGEN_MODELS = [
    "imagen-3.0-generate-002",
    "imagen-3.0-generate-001",
]

GEMINI_IMAGE_MODELS = [
    "gemini-2.0-flash-preview-image-generation",
    "gemini-2.0-flash-exp",
]


def parse_args():
    parser = argparse.ArgumentParser(description="Generate an image with Google AI.")
    parser.add_argument("--prompt", required=True, help="Text prompt for image generation.")
    parser.add_argument("--output", required=True, help="Output file path for the generated image.")
    parser.add_argument("--api-key", required=True, help="Google AI API key.")
    parser.add_argument("--aspect-ratio", default="1:1", choices=ASPECT_RATIO_OPTIONS,
                        help="Aspect ratio of the generated image.")
    parser.add_argument("--resolution", default="1K",
                        help="Resolution hint (informational, actual resolution depends on API).")
    parser.add_argument("--model", default=None,
                        help="Model to use (auto-detected if not specified).")
    return parser.parse_args()


def try_imagen_api(api_key, model, prompt, aspect_ratio):
    """Try the Imagen-specific generateImages endpoint."""
    url = (
        f"https://generativelanguage.googleapis.com/v1beta/models/"
        f"{model}:generateImages?key={api_key}"
    )
    payload = {
        "prompt": prompt,
        "config": {
            "numberOfImages": 1,
            "aspectRatio": aspect_ratio,
            "safetyFilterLevel": "BLOCK_ONLY_HIGH",
        },
    }
    data = json.dumps(payload).encode("utf-8")
    req = urllib_request.Request(url, data=data,
                                headers={"Content-Type": "application/json"}, method="POST")

    with urllib_request.urlopen(req, timeout=180) as resp:
        result = json.loads(resp.read().decode("utf-8"))

    generated = result.get("generatedImages", [])
    if not generated:
        return None

    image_b64 = generated[0].get("image", {}).get("imageBytes")
    if not image_b64:
        image_b64 = generated[0].get("bytesBase64Encoded")
    return base64.b64decode(image_b64) if image_b64 else None


def try_gemini_api(api_key, model, prompt, aspect_ratio):
    """Try Gemini generateContent with image output."""
    url = (
        f"https://generativelanguage.googleapis.com/v1beta/models/"
        f"{model}:generateContent?key={api_key}"
    )
    enhanced_prompt = (
        f"Generate an image with aspect ratio {aspect_ratio}. {prompt}"
    )
    payload = {
        "contents": [
            {
                "parts": [
                    {"text": enhanced_prompt}
                ]
            }
        ],
        "generationConfig": {
            "responseModalities": ["TEXT", "IMAGE"],
        },
    }
    data = json.dumps(payload).encode("utf-8")
    req = urllib_request.Request(url, data=data,
                                headers={"Content-Type": "application/json"}, method="POST")

    with urllib_request.urlopen(req, timeout=180) as resp:
        result = json.loads(resp.read().decode("utf-8"))

    # Extract image from Gemini response
    candidates = result.get("candidates", [])
    if not candidates:
        print(f"No candidates in response: {json.dumps(result, indent=2)[:500]}", file=sys.stderr)
        return None

    parts = candidates[0].get("content", {}).get("parts", [])
    for part in parts:
        inline_data = part.get("inlineData", {})
        if inline_data.get("mimeType", "").startswith("image/"):
            return base64.b64decode(inline_data["data"])

    print(f"No image parts found. Parts: {[list(p.keys()) for p in parts]}", file=sys.stderr)
    return None


def main():
    args = parse_args()

    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    print(f"Aspect ratio: {args.aspect_ratio}")
    print(f"Output: {args.output}")

    image_bytes = None

    # If a specific model is given, try it first
    if args.model:
        models_to_try = [args.model]
    else:
        models_to_try = IMAGEN_MODELS + GEMINI_IMAGE_MODELS

    for model in models_to_try:
        print(f"Trying model '{model}'...")
        try:
            if model.startswith("imagen"):
                image_bytes = try_imagen_api(args.api_key, model, args.prompt, args.aspect_ratio)
            else:
                image_bytes = try_gemini_api(args.api_key, model, args.prompt, args.aspect_ratio)

            if image_bytes:
                print(f"Success with model '{model}'!")
                break
            else:
                print(f"Model '{model}' returned no image data.", file=sys.stderr)
        except Exception as e:
            err_msg = str(e)
            if hasattr(e, "read"):
                try:
                    err_body = e.read().decode("utf-8", errors="replace")
                    # Try to extract meaningful error
                    try:
                        err_json = json.loads(err_body)
                        err_msg = err_json.get("error", {}).get("message", err_body[:200])
                    except json.JSONDecodeError:
                        err_msg = err_body[:200]
                except Exception:
                    pass
            print(f"Model '{model}' failed: {err_msg}", file=sys.stderr)
            continue

    if not image_bytes:
        print("ERROR: All models failed to generate an image.", file=sys.stderr)
        sys.exit(1)

    output_path.write_bytes(image_bytes)
    print(f"Image saved to {output_path}")
    print(f"File size: {output_path.stat().st_size / 1024:.1f} KB")


if __name__ == "__main__":
    main()
