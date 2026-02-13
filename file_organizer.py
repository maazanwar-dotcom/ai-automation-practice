import os
import shutil

# 1) CHANGE THIS PATH to the folder you want to organize
FOLDER_TO_ORGANIZE = r"C:\Users\anwar\OneDrive\Desktop"

# 2) Rules: file extensions mapped to destination folder names
RULES = {
    "Images": [".jpg", ".jpeg", ".png", ".webp"],
    "Documents": [".pdf", ".docx", ".txt"],
    "Data": [".csv", ".xlsx", ".json"]
}

def get_destination_folder(filename: str) -> str:
    """
    Decide which folder a file should go into based on its extension.
    """
    _, ext = os.path.splitext(filename)
    ext = ext.lower()

    for folder_name, extensions in RULES.items():
        if ext in extensions:
            return folder_name

    return "Other"

def organize_folder(folder_path: str) -> None:
    """
    Organize files in the given folder into subfolders based on extension.
    """
    if not os.path.exists(folder_path):
        print("Folder does not exist:", folder_path)
        return

    # List everything in the folder
    items = os.listdir(folder_path)

    moved_count = 0

    for item in items:
        full_path = os.path.join(folder_path, item)

        # Skip subfolders; only move files
        if os.path.isdir(full_path):
            continue

        destination_folder = get_destination_folder(item)
        destination_path = os.path.join(folder_path, destination_folder)

        # Create destination folder if it doesn't exist
        os.makedirs(destination_path, exist_ok=True)

        # Move file
        new_location = os.path.join(destination_path, item)
        shutil.move(full_path, new_location)
        moved_count += 1
        print(f"Moved: {item}  -->  {destination_folder}/")

    print("\nDone!")
    print("Total files moved:", moved_count)

if __name__ == "__main__":
    organize_folder(FOLDER_TO_ORGANIZE)
