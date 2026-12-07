import asyncio
import os
import httpx
from dotenv import load_dotenv

load_dotenv()

HEADER_FIELDS = ["invoice_date", "book_doc_no", "vendor_tax_id", "subtotal_amount", "vat_amount", "total_amount"]

def find_matching_dataset(ext: dict | None, datasets: dict) -> str | None:
    if not ext:
        return None
    ext_doc = str(ext.get("book_doc_no") or "").strip()
    ext_tot = float(ext.get("total_amount") or 0)
    # 1. จับคู่จากเลขที่ใบกำกับก่อน
    if ext_doc:
        for did, exp in datasets.items():
            if str(exp.get("book_doc_no") or "").strip() == ext_doc:
                return did
    # 2. ถ้าไม่มีเลขที่บิล จับคู่จากยอดรวม + วันที่
    ext_date = str(ext.get("invoice_date") or "").strip()
    for did, exp in datasets.items():
        if abs(float(exp.get("total_amount") or 0) - ext_tot) <= 0.02:
            if not ext_date or str(exp.get("invoice_date") or "").strip() == ext_date:
                return did
    return None

def score_run(exp: dict, ext: dict | None) -> tuple[float, float, float]:
    if not ext:
        return 0.0, 0.0, 0.0

    h_match = 0
    for f in HEADER_FIELDS:
        ev, av = exp.get(f), ext.get(f)
        if f in ("subtotal_amount", "vat_amount", "total_amount"):
            try:
                if abs(float(ev or 0) - float(av or 0)) <= 0.02:
                    h_match += 1
            except (TypeError, ValueError):
                pass
        else:
            if str(ev or "").strip() == str(av or "").strip():
                h_match += 1
    header_pct = round(h_match / len(HEADER_FIELDS) * 100, 2)

    exp_items = exp.get("items") or []
    ext_items = ext.get("items") or []
    if not exp_items:
        return header_pct, (100.0 if not ext_items else 0.0), (100.0 if not ext_items else 0.0)

    item_match = 0
    cat_match = 0
    for idx, ei in enumerate(exp_items):
        if idx < len(ext_items):
            ai = ext_items[idx]
            try:
                if abs(float(ei.get("line_total", 0)) - float(ai.get("line_total", 0))) <= 0.50:
                    item_match += 1
            except (TypeError, ValueError):
                pass
            if str(ei.get("category_code", "")).upper() == str(ai.get("category_code", "")).upper():
                cat_match += 1

    return header_pct, round(item_match / len(exp_items) * 100, 2), round(cat_match / len(exp_items) * 100, 2)

async def main() -> None:
    url = os.environ["SUPABASE_URL"].strip().rstrip("/")
    key = os.environ["SUPABASE_SERVICE_ROLE_KEY"].strip()
    headers = {"apikey": key, "Authorization": f"Bearer {key}", "Content-Type": "application/json"}

    async with httpx.AsyncClient(timeout=20.0) as client:
        ds_res = await client.get(f"{url}/rest/v1/benchmark_datasets?select=dataset_id,expected_json", headers=headers)
        ds_res.raise_for_status()
        datasets = {r["dataset_id"]: r["expected_json"] for r in ds_res.json()}

        runs_res = await client.get(f"{url}/rest/v1/benchmark_runs?select=run_id,dataset_id,model_name,extracted_json", headers=headers)
        runs_res.raise_for_status()

        for run in runs_res.json():
            did = run.get("dataset_id") or find_matching_dataset(run.get("extracted_json"), datasets)
            if not did or did not in datasets:
                print(f"[SKIP] run_id={run['run_id']} (จับคู่เฉลยไม่พบ)")
                continue
            h_pct, i_pct, c_pct = score_run(datasets[did], run.get("extracted_json"))
            await client.patch(
                f"{url}/rest/v1/benchmark_runs?run_id=eq.{run['run_id']}",
                headers=headers,
                json={"dataset_id": did, "header_accuracy_pct": h_pct, "item_accuracy_pct": i_pct, "category_accuracy_pct": c_pct},
            )
            print(f"{did} | {run['model_name']} -> Header={h_pct}% | Items={i_pct}% | Cat(A-R)={c_pct}%")

if __name__ == "__main__":
    asyncio.run(main())