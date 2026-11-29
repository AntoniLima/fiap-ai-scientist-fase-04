"""Baixa a base da Olist do Kaggle
Uso:
    python ingest.py             # só baixa para data/raw
    python ingest.py --upload    # envia para o Databricks
"""
import argparse
import shutil
from pathlib import Path

import kagglehub
from dotenv import load_dotenv

DATASET = "olistbr/brazilian-ecommerce"
RAW_DIR = Path("data/raw")

EXPECTED = {
    "olist_customers_dataset.csv",
    "olist_geolocation_dataset.csv",
    "olist_order_items_dataset.csv",
    "olist_order_payments_dataset.csv",
    "olist_order_reviews_dataset.csv",
    "olist_orders_dataset.csv",
    "olist_products_dataset.csv",
    "olist_sellers_dataset.csv",
    "product_category_name_translation.csv",
}

#Destino
CATALOG = "workspace"
SCHEMA = "bronze"
VOLUME = "raw"


def download() -> list[Path]:
    cache = Path(kagglehub.dataset_download(DATASET))
    RAW_DIR.mkdir(parents=True, exist_ok=True)

    files = []
    for src in cache.glob("*.csv"):
        dst = RAW_DIR / src.name
        shutil.copy2(src, dst)
        files.append(dst)

    missing = EXPECTED - {f.name for f in files}
    if missing:
        raise RuntimeError(f"Arquivos faltando no download: {sorted(missing)}")

    for f in sorted(files):
        print(f"{f.name:45} {f.stat().st_size / 1e6:6.1f} MB")
    return files


def upload(files: list[Path]) -> None:
    from databricks.sdk import WorkspaceClient
    from databricks.sdk.errors import DatabricksError
    from databricks.sdk.service.catalog import VolumeType

    wC = WorkspaceClient()  # lê DATABRICKS_HOST e DATABRICKS_TOKEN do ambiente

    # # cria schema e volume na primeira execução; nas próximas só segue
    # for create in (
    #     lambda: wC.schemas.create(name=SCHEMA, catalog_name=CATALOG),
    #     lambda: wC.volumes.create(catalog_name=CATALOG, schema_name=SCHEMA,
    #                              name=VOLUME, volume_type=VolumeType.MANAGED),
    # ):
    #     try:
    #         create()
    #     except DatabricksError as e:
    #         if "already exists" not in str(e).lower():
    #             raise

    # base = f"/Volumes/{CATALOG}/{SCHEMA}/{VOLUME}"
    # for f in files:
    #     with f.open("rb") as fh:
    #         wC.files.upload(f"{base}/{f.name}", fh, overwrite=True)
    #     print(f"enviado: {base}/{f.name}")


if __name__ == "__main__":
    load_dotenv()

    parser = argparse.ArgumentParser()
    parser.add_argument("--upload", action="store_true", help="envia os CSVs para o Databricks")
    args = parser.parse_args()

    files = download()
    if args.upload:
        upload(files)
