"""Load the Olist CSV files from data/olist/ into data/olist.duckdb."""

import sys

from askduck.config import DEFAULT_DB, PROJECT_ROOT
from askduck.ingest.loader import load_files

SOURCE = PROJECT_ROOT / "data" / "olist"

# product_category_name_translation.csv is left out on purpose. Working out what the
# Portuguese names mean is the catalog's job, and that file is the answer key.
TABLES = {
    "customers": "olist_customers_dataset.csv",
    "geolocation": "olist_geolocation_dataset.csv",
    "order_items": "olist_order_items_dataset.csv",
    "order_payments": "olist_order_payments_dataset.csv",
    "order_reviews": "olist_order_reviews_dataset.csv",
    "orders": "olist_orders_dataset.csv",
    "products": "olist_products_dataset.csv",
    "sellers": "olist_sellers_dataset.csv",
}
ZIP_CODES = {
    "customers": ["customer_zip_code_prefix"],
    "geolocation": ["geolocation_zip_code_prefix"],
    "sellers": ["seller_zip_code_prefix"],
}


def main():
    # Unzipping often adds a folder of its own, so look in subfolders too.
    found = {path.name: path for path in SOURCE.rglob("*.csv")}
    missing = [name for name in TABLES.values() if name not in found]
    if missing:
        sys.exit(
            f"Missing from {SOURCE}:\n  "
            + "\n  ".join(missing)
            + "\n\nDownload 'Brazilian E-Commerce Public Dataset by Olist' from Kaggle and "
            "unzip it there."
        )
    files = {table: found[name] for table, name in TABLES.items()}
    for table, rows in load_files(DEFAULT_DB, files, ZIP_CODES).items():
        print(f"{table:<16}{rows:>10,} rows")
    print(f"\nSaved to {DEFAULT_DB.relative_to(PROJECT_ROOT)}")


if __name__ == "__main__":
    main()
