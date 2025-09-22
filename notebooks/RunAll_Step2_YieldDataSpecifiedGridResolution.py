import os
import papermill as pm

data_root = "/media/uddhav/My_Passport/00_STAVROS_LAB/Harvest_2024/datasets/YieldEstimationHarvest2024_DataRelease"

# Path to the single notebook you want to run
notebook_to_run = (
    "/home/uddhav/iCarritoYieldEstimationandMapping/notebooks/Step2:GetYieldDataSpecifiedGridResolutionBothFields.ipynb"
)

FIELD_NAME = "SantaMaria"  # SantaMaria or Salinas
print(f"FIELD_NAME: {FIELD_NAME}")

data_folder = os.path.join(data_root, "results", FIELD_NAME)

for folder in sorted(os.listdir(data_folder)):
    if folder.startswith("yield"):
        continue
    folder_path = os.path.join(data_folder, folder)

    if os.path.isdir(folder_path):
        try:
            print(f"Running notebook for folder: {folder_path}")
            pm.execute_notebook(
                notebook_to_run,  # Input notebook path
                notebook_to_run,  # Execute the notebook in-place
                parameters={
                    "data_root": data_root,
                    "date_time": folder,
                    "field": FIELD_NAME,
                },
            )
        except Exception as e:
            print(f"Error occurred while running notebook for {folder_path}: {e}")
