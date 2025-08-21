import subprocess

datasets = ["Pavia University", "Indian Pines", "Kenedy"]

for ds in datasets:
    for use_pca in [True, False]:
        subprocess.run(["python", "train_one.py", ds, str(use_pca)])
