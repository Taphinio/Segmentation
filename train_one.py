import sys
from main import train_one_dataset

name = sys.argv[1]
use_pca = sys.argv[2].lower() == "true"
train_one_dataset(name, use_pca)
