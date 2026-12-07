import asyncio
import mimetypes
import re
from pathlib import Path
from dotenv import load_dotenv
from app.ai_service import extract_receipt_with_metrics
from app.benchmark_logger import log_benchmark_run
from app.schemas import BenchmarkRunPayload

load_dotenv()

async def main() -> None:
    folder = Path("sample_receipts")
    images = sorted([p for p in folder.iterdir() if p.suffix.lower() in {".png", ".jpg", ".jpeg"}])
    print(f"Found {len(images)} receipt images in {folder}/")

    for img_path in images:
        m = re.match(r"^(B\d+)_", img_path.name)
        dataset_id = m.group(1) if m else None

        mime_type, _ = mimetypes.guess_type(img_path)
        result = await extract_receipt_with_metrics(img_path.read_bytes(), mime_type or "image/jpeg")

        payload = BenchmarkRunPayload(
            dataset_id=dataset_id,
            provider=result["provider"],
            model_name=result["model_name"],
            extracted_json=result["extracted_json"],
            is_valid_json=result["is_valid_json"],
            is_blurry_detected=result["is_blurry_detected"],
            latency_ms=result["latency_ms"],
            input_channel="BATCH",
            input_tokens=result["input_tokens"],
            output_tokens=result["output_tokens"],
            total_tokens=result["total_tokens"],
        )
        await log_benchmark_run(payload)
        print(
            f"[OK] {img_path.name} (dataset_id={dataset_id}) | {result['model_name']} | "
            f"{result['latency_ms']} ms | tokens={result['total_tokens']} | blurry={result['is_blurry_detected']}"
        )

if __name__ == "__main__":
    asyncio.run(main())