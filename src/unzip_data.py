import zipfile
import os
import sys

def main():
    zip_path = "DataSet.zip"
    extract_path = "data"
    
    if not os.path.exists(zip_path):
        print(f"Error: {zip_path} not found in the current directory.")
        sys.exit(1)
        
    print(f"Extracting {zip_path} to '{extract_path}/' directory...")
    os.makedirs(extract_path, exist_ok=True)
    
    with zipfile.ZipFile(zip_path, 'r') as zip_ref:
        # Extract files
        members = zip_ref.namelist()
        for member in members:
            print(f" - Extracting {member}...")
            zip_ref.extract(member, extract_path)
            
    print("Data extraction complete!")

if __name__ == "__main__":
    main()
