"""
Kaggle dataset downloader for the E-Commerce Customer Intelligence project.
Downloads both UCI Online Retail II and Kaggle Ecommerce Behavior datasets.
"""
import os
import sys
import subprocess
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from dotenv import load_dotenv
load_dotenv()

from rich.console import Console
from rich.panel import Panel

console = Console()


def check_kaggle_credentials() -> bool:
    """Verify Kaggle credentials are configured."""
    username = os.getenv("KAGGLE_USERNAME")
    key = os.getenv("KAGGLE_KEY")

    if not username or not key:
        console.print("[red]❌ Kaggle credentials not found![/red]")
        console.print("\nPlease set in your .env file:")
        console.print("  KAGGLE_USERNAME=your_username")
        console.print("  KAGGLE_KEY=your_api_key")
        console.print("\nGet your API key from: https://www.kaggle.com/settings/account")
        return False

    # Write kaggle.json for CLI
    kaggle_dir = Path.home() / ".kaggle"
    kaggle_dir.mkdir(exist_ok=True)
    kaggle_json = kaggle_dir / "kaggle.json"
    kaggle_json.write_text(f'{{"username":"{username}","key":"{key}"}}')
    kaggle_json.chmod(0o600)
    console.print(f"[green]✅ Kaggle credentials configured for: {username}[/green]")
    return True


def download_kaggle_dataset(dataset_id: str, output_dir: str, filename: str = None) -> bool:
    """Download a Kaggle dataset."""
    Path(output_dir).mkdir(parents=True, exist_ok=True)
    cmd = ["kaggle", "datasets", "download", "-d", dataset_id, "-p", output_dir, "--unzip"]
    if filename:
        cmd += ["-f", filename]

    console.print(f"  Downloading [cyan]{dataset_id}[/cyan]...")
    try:
        result = subprocess.run(cmd, capture_output=True, text=True, timeout=600)
        if result.returncode == 0:
            console.print(f"  [green]✅ Downloaded to {output_dir}[/green]")
            return True
        else:
            console.print(f"  [red]❌ Failed: {result.stderr}[/red]")
            return False
    except subprocess.TimeoutExpired:
        console.print("  [red]❌ Download timed out (>10 min)[/red]")
        return False
    except FileNotFoundError:
        console.print("  [red]❌ Kaggle CLI not found. Run: pip install kaggle[/red]")
        return False


def main():
    console.print(Panel.fit(
        "[bold cyan]E-Commerce Dataset Downloader[/bold cyan]\n"
        "[dim]Downloading Kaggle + UCI datasets[/dim]",
        border_style="cyan"
    ))

    if not check_kaggle_credentials():
        sys.exit(1)

    datasets = [
        {
            "name": "Kaggle E-Commerce Behavior (Multi-category store)",
            "id": "mkechinov/ecommerce-behavior-data-from-multi-category-store",
            "output": "data/raw",
            "files": ["2019-Oct.csv", "2019-Nov.csv"],
            "size": "~2.5 GB",
        },
        {
            "name": "UCI Online Retail II",
            "id": "mashlyn/online-retail-ii-uci",
            "output": "data/raw",
            "files": None,   # Download full dataset
            "size": "~45 MB",
        },
    ]

    results = {}
    for ds in datasets:
        console.print(f"\n[bold]{ds['name']}[/bold] ({ds['size']})")
        if ds["files"]:
            success = all(
                download_kaggle_dataset(ds["id"], ds["output"], f) for f in ds["files"]
            )
        else:
            success = download_kaggle_dataset(ds["id"], ds["output"])
        results[ds["name"]] = success

    console.print("\n[bold]Download Summary[/bold]")
    for name, ok in results.items():
        icon = "✅" if ok else "❌"
        console.print(f"  {icon} {name}")

    console.print("\n[bold green]Next step:[/bold green] Run [cyan]make train[/cyan] or [cyan]python scripts/train_pipeline.py[/cyan]")


if __name__ == "__main__":
    main()
