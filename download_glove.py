"""Download GloVe embeddings if not present."""
import os
import urllib.request
import zipfile

GLOVE_URL = "https://nlp.stanford.edu/data/glove.6B.zip"
GLOVE_DIR = os.path.join(os.path.dirname(__file__), "data")
GLOVE_FILE = os.path.join(GLOVE_DIR, "glove.6B.50d.txt")


def download():
    if os.path.exists(GLOVE_FILE):
        print("GloVe already downloaded.")
        return

    os.makedirs(GLOVE_DIR, exist_ok=True)
    zip_path = os.path.join(GLOVE_DIR, "glove.6B.zip")

    print("Downloading GloVe (822 MB)... this may take a while.")
    urllib.request.urlretrieve(GLOVE_URL, zip_path)

    print("Extracting glove.6B.50d.txt...")
    with zipfile.ZipFile(zip_path, "r") as z:
        z.extract("glove.6B.50d.txt", GLOVE_DIR)

    os.remove(zip_path)
    print("Done!")


if __name__ == "__main__":
    download()
