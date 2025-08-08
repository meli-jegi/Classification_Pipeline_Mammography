import os
import shutil
import argparse
import pandas as pd
import pydicom
import numpy as np
import cv2
from tqdm import tqdm
from collections import defaultdict
import glob

def parse_args():
    parser = argparse.ArgumentParser(description="Split CBIS-DDSM into benign and malignant subsets, convert DICOMs to JPEG.")
    parser.add_argument("--train_csv", required=True, help="Path to train CSV")
    parser.add_argument("--test_csv", required=True, help="Path to test CSV")
    parser.add_argument("--images_root", required=True, help="Root directory where CBIS-DDSM DICOM files are stored")
    parser.add_argument("--output_dir", required=True, help="Directory to save processed JPEG splits")
    return parser.parse_args()

def dicom_to_jpg(dicom_path, output_path):
    try:
        dcm = pydicom.dcmread(dicom_path)
        img = dcm.pixel_array.astype(float)
        img = (np.maximum(img, 0) / img.max()) * 255.0
        img = np.uint8(img)

        os.makedirs(os.path.dirname(output_path), exist_ok=True)
        cv2.imwrite(output_path, img)
        return True
    except Exception as e:
        print(f"[ERROR] Failed to convert {dicom_path} to JPG: {e}")
        return False

def filter_and_group(csv_path):
    df = pd.read_csv(csv_path)

    print(f"\nLoaded {csv_path}: {len(df)} rows")
    df['pathology'] = df['pathology'].str.upper()
    df = df[df['pathology'].isin(['BENIGN', 'MALIGNANT'])]
    print(f"Filtered to BENIGN and MALIGNANT: {len(df)} rows")

    grouped = defaultdict(list)
    pathology_per_patient = defaultdict(set)

    for _, row in df.iterrows():
        patient_id = str(row['patient_id']).strip()
        pathology = row['pathology'].strip().upper()
        grouped[patient_id].append(row)
        pathology_per_patient[patient_id].add(pathology)

    #remove patients with mixed labels
    filtered_grouped = {
        pid: rows for pid, rows in grouped.items()
        if len(pathology_per_patient[pid]) == 1
    }

    dropped = len(grouped) - len(filtered_grouped)
    print(f"Removed {dropped} patients with mixed BENIGN and MALIGNANT labels")
    return filtered_grouped

def process_split(grouped_data, split_name, images_root, output_dir):
    total_samples = 0
    print(f"\nProcessing {split_name} split with {len(grouped_data)} patients...")

    for patient_id in tqdm(grouped_data):
        rows = grouped_data[patient_id]
        for row in rows:
            pathology = row['pathology'].upper()
            if pathology not in ['BENIGN', 'MALIGNANT']:
                continue

            rel_root = row['image file path'].strip().split('/')[0]
            search_dir = os.path.join(images_root, rel_root)

            if not os.path.isdir(search_dir):
                print(f"[SKIPPED] Missing folder: {search_dir}")
                continue

            dicom_files = glob.glob(os.path.join(search_dir, '**', '*.dcm'), recursive=True)
            if len(dicom_files) == 0:
                print(f"[SKIPPED] No DICOM in: {search_dir}")
                continue

            dicom_path = dicom_files[0]  # use the first DICOM file found
            filename = f"{patient_id}_{os.path.basename(dicom_path).replace('.dcm', '.jpg')}"
            save_path = os.path.join(output_dir, split_name, pathology.lower(), filename)

            success = dicom_to_jpg(dicom_path, save_path)
            if success:
                total_samples += 1

    print(f"{split_name.capitalize()} set processed: {len(grouped_data)} patients | {total_samples} samples converted.")

def main():
    args = parse_args()

    for folder in ['train', 'test']:
        for label in ['benign', 'malignant']:
            os.makedirs(os.path.join(args.output_dir, folder, label), exist_ok=True)

    print("Reading and grouping train data...")
    train_data = filter_and_group(args.train_csv)
    print("Reading and grouping test data...")
    test_data = filter_and_group(args.test_csv)

    print(f"\nTrain patients: {len(train_data)}")
    print(f"Test patients: {len(test_data)}")

    process_split(train_data, 'train', args.images_root, args.output_dir)
    process_split(test_data, 'test', args.images_root, args.output_dir)

if __name__ == "__main__":
    main()
