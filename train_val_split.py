import os
import shutil
import argparse
from collections import defaultdict
from sklearn.model_selection import train_test_split

def extract_patient_id(filename):
    #extract 'P_00004' from 'P_00004_1-1.jpg'
    return '_'.join(filename.split('_')[:2])

def collect_image_paths(data_dir):
    image_paths = []
    class_names = []
    for class_name in os.listdir(data_dir):
        class_dir = os.path.join(data_dir, class_name)
        if not os.path.isdir(class_dir):
            continue
        for fname in os.listdir(class_dir):
            if fname.lower().endswith(('.jpg', '.jpeg', '.png')):
                image_paths.append(os.path.join(class_dir, fname))
                class_names.append(class_name)
    return image_paths, class_names

def main(args):
    print("Collecting image paths...")
    image_paths, class_names = collect_image_paths(args.original_train_dir)

    if len(image_paths) == 0:
        print("No images found.")
        return

    class_counts = defaultdict(int)
    pid_to_images = defaultdict(list)

    for path in image_paths:
        fname = os.path.basename(path)
        class_name = os.path.basename(os.path.dirname(path))
        patient_id = extract_patient_id(fname)
        class_counts[class_name] += 1
        pid_to_images[patient_id].append((path, class_name))

    print("\n--- CLASS DISTRIBUTION ---")
    for cls, count in class_counts.items():
        print(f"{cls}: {count} images")

    all_patients = list(pid_to_images.keys())
    if len(all_patients) < 2:
        print(f"\nERROR: Only {len(all_patients)} unique patient(s) found. Cannot split. Check folder structure.")
        return

    train_pids, val_pids = train_test_split(all_patients, test_size=args.val_split, random_state=42)

    def copy_split(pids, split_name):
        split_dir = os.path.join(args.output_dir, split_name)
        for pid in pids:
            for path, class_name in pid_to_images[pid]:
                dest_dir = os.path.join(split_dir, class_name)
                os.makedirs(dest_dir, exist_ok=True)
                shutil.copy2(path, os.path.join(dest_dir, os.path.basename(path)))
        return split_dir

    train_dir = copy_split(train_pids, 'train')
    val_dir = copy_split(val_pids, 'val')

    print("\n--- SPLIT SUMMARY ---")
    print(f"Total images: {len(image_paths)}")
    print(f"Total patients: {len(all_patients)}")
    print(f"Train patients: {len(train_pids)} → Images: {sum(len(pid_to_images[pid]) for pid in train_pids)}")
    print(f"Val patients: {len(val_pids)} → Images: {sum(len(pid_to_images[pid]) for pid in val_pids)}")
    print(f"Train directory: {train_dir}")
    print(f"Val directory: {val_dir}")

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--original_train_dir', type=str, required=True, help="Path to original 'train_1' folder containing class subfolders")
    parser.add_argument('--output_dir', type=str, required=True, help="Output base directory to save new train/val folders")
    parser.add_argument('--val_split', type=float, default=0.2, help="Validation split ratio (e.g., 0.2 for 20%)")
    args = parser.parse_args()
    main(args)


