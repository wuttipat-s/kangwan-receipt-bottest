import os
import httpx
from app.schemas import BenchmarkRunPayload

async def log_benchmark_run(data: BenchmarkRunPayload) -> None:
    supabase_url = os.environ["SUPABASE_URL"].rstrip("/")
    service_key = os.environ["SUPABASE_SERVICE_ROLE_KEY"]

    async with httpx.AsyncClient(timeout=15.0) as client:
        res = await client.post(
            f"{supabase_url}/rest/v1/benchmark_runs",
            headers={
                "apikey": service_key,
                "Authorization": f"Bearer {service_key}",
                "Content-Type": "application/json",
                "Prefer": "return=minimal",
            },
            json=data.model_dump(exclude_none=True),
        )
        res.raise_for_status()