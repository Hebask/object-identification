from pathlib import Path
import urllib.request

URL = "https://ultralytics.com/images/bus.jpg"


def main():
    out_dir = Path("data") / "sample"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / "bus.jpg"
    urllib.request.urlretrieve(URL, out_path)
    print(f"Downloaded sample image to: {out_path.resolve()}")


if __name__ == "__main__":
    main()