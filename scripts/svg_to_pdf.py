import argparse
import shutil
import subprocess
from pathlib import Path


def convert_svg_dir(in_dir: Path, out_dir: Path | None = None) -> list[Path]:
    target_dir = out_dir or in_dir
    svgs = sorted(in_dir.glob("*.svg"))
    if not svgs:
        print(f"No SVG files found in {in_dir}")
        return []

    target_dir.mkdir(parents=True, exist_ok=True)
    has_cairosvg = False
    try:
        import cairosvg  # type: ignore
        has_cairosvg = True
    except ImportError:
        cairosvg = None

    inkscape = shutil.which("inkscape")
    if not has_cairosvg and not inkscape:
        raise RuntimeError(
            "No SVG-to-PDF converter found (install cairosvg in .venv or inkscape on PATH)."
        )

    outputs: list[Path] = []
    for svg in svgs:
        pdf_path = target_dir / f"{svg.stem}.pdf"
        if has_cairosvg:
            cairosvg.svg2pdf(url=str(svg), write_to=str(pdf_path))
        else:
            subprocess.run(
                [inkscape, str(svg), "--export-type=pdf", f"--export-filename={pdf_path}"],
                check=True,
            )
        outputs.append(pdf_path)
        print(f"Converted {svg.name} -> {pdf_path.name}")
    return outputs


def main() -> None:
    parser = argparse.ArgumentParser(description="Convert SVG figures to PDF for LNCS.")
    parser.add_argument("--in-dir", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, default=None)
    args = parser.parse_args()
    convert_svg_dir(args.in_dir, args.out_dir)


if __name__ == "__main__":
    main()