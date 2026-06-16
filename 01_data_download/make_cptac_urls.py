#!/usr/bin/env python3
"""
Generate wget download lists for CPTAC pathology whole-slide images (.svs).

CPTAC histopathology images are hosted on the TCIA pathology portal (pathdb),
NOT on GDC. A master manifest CSV lists a direct HTTPS `wsiimage_url` for every
slide, so no Aspera client is needed -- plain wget/curl works.

Usage:
    python make_cptac_urls.py                 # PDA + LUAD (one slide per patient)
    python make_cptac_urls.py --all           # also write full (all slides) lists

Outputs (current dir):
    urls_pda_one_per_patient.txt , urls_luad_one_per_patient.txt
    urls_pda_all.txt , urls_luad_all.txt        (with --all)
"""
import argparse, csv, io, os, urllib.request

MANIFEST_URL = ("https://pathdb.cancerimagingarchive.net/system/files/"
                "collectionmetadata/202401/cohort_builder_v1_01-16-2024.csv")
COLLECTIONS = {"pda": "CPTAC-PDA", "luad": "CPTAC-LUAD"}   # -> TCGA-PAAD / TCGA-LUAD


def load_manifest(path="cohort_builder_v1_01-16-2024.csv"):
    if not os.path.exists(path):
        print("downloading manifest ...")
        urllib.request.urlretrieve(MANIFEST_URL, path)
    # the file contains a few non-utf8 bytes; latin-1 is safe
    with open(path, encoding="latin-1") as f:
        return list(csv.DictReader(f))


def https(u):  # the manifest sometimes lists http:// (redirects to https)
    return u.replace("http://", "https://", 1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--all", action="store_true", help="also write full per-slide lists")
    args = ap.parse_args()
    rows = load_manifest()

    for tag, coll in COLLECTIONS.items():
        sub = [r for r in rows if r["collection"] == coll]
        # one representative slide per patient (sorted slide_id -> reproducible)
        by_pt = {}
        for r in sorted(sub, key=lambda x: x["slide_id"]):
            by_pt.setdefault(r["patient_id"], r)
        with open(f"urls_{tag}_one_per_patient.txt", "w") as f:
            for r in by_pt.values():
                f.write(https(r["wsiimage_url"]) + "\n")
        if args.all:
            with open(f"urls_{tag}_all.txt", "w") as f:
                for r in sub:
                    f.write(https(r["wsiimage_url"]) + "\n")
        print(f"{coll}: {len(sub)} slides / {len(by_pt)} patients")


if __name__ == "__main__":
    main()
