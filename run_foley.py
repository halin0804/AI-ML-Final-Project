"""Launch the real-time Foley controller or verify the bundled clap example."""
import argparse
import csv
import importlib.util
import os
from pathlib import Path
import subprocess
import sys
import wave

ROOT = Path(__file__).resolve().parent
LOCAL = ROOT / ".venv" / ("Scripts/python.exe" if os.name == "nt" else "bin/python")
SAMPLE = ROOT / "data/raw_keypoints/T03.npz"
OUTPUT = ROOT / "private/foley_example.wav"
MODES = {"1": "replay", "2": "camera", "3": "export"}


def choose():
    print("""
    MOTION / FOLEY
    1   Play the recorded clap skeleton with sound
    2   Start live camera and sound
    3   Save a WAV and event table without camera or speakers
    Q   Quit
""")
    while True:
        key = input("Select 1, 2, 3 or Q  [1]  ").strip().lower() or "1"
        if key == "q":
            raise SystemExit(0)
        if key in MODES:
            return MODES[key]


def environment(mode):
    required = ["numpy", "scipy", "torch", "matplotlib", "PIL", "cv2"]
    if mode != "export":
        required.append("sounddevice")
    if mode == "camera":
        required.append("mediapipe")
    missing = [lib for lib in required if importlib.util.find_spec(lib) is None]
    if not missing:
        return sys.executable
    print("Missing packages:", ", ".join(missing))
    if sys.version_info[:2] != (3, 11):
        raise SystemExit("Use Python 3.11 to install the project dependencies. See README.md.")
    requirements = "requirements.txt" if mode == "camera" else "requirements-replay.txt"
    install = ["-r", requirements]
    if mode == "replay":
        install.append("sounddevice==0.5.6")
    print("First use requires a download. Install", " ".join(install), "in the project .venv?")
    if not sys.stdin.isatty() or input("Install [y/N]  ").strip().lower() not in {"y", "yes"}:
        raise SystemExit("No packages installed. See README.md for manual setup.")
    if not LOCAL.is_file():
        subprocess.run([sys.executable, "-m", "venv", ".venv"], check=True)
    subprocess.run([str(LOCAL), "-m", "pip", "install", *install], check=True)
    return str(LOCAL)


def verify(path):
    with wave.open(str(path), "rb") as wav:
        duration = wav.getnframes() / wav.getframerate()
        samples = wav.readframes(wav.getnframes())
        if wav.getframerate() != 48000 or wav.getnchannels() != 1 or not any(samples):
            raise SystemExit("Expected non-silent mono 48 kHz audio.")
    with path.with_suffix(".csv").open(newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    times = [float(row["scheduled_s"]) for row in rows]
    if not times or not all(0 <= t < duration for t in times) or times != sorted(times):
        raise SystemExit("Invalid event timestamps.")
    print(f"Verified {duration:.2f} s of synthesized audio and {len(times)} scheduled impacts.")
    print(path, path.with_suffix(".csv"), sep="\n")


def main():
    os.chdir(ROOT)
    os.environ.pop("HAR_FOLEY_ROOT", None)
    os.environ.setdefault("MPLCONFIGDIR", str(ROOT / "private/matplotlib"))
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", nargs="?", choices=MODES.values())
    parser.add_argument("--camera-index", type=int, default=0)
    parser.add_argument("--device", type=int, help="Audio output device index")
    parser.add_argument("--contacts-only", action="store_true")
    parser.add_argument("--output", type=Path, default=OUTPUT, help="WAV path for export mode")
    args = parser.parse_args()
    mode = args.mode or choose()
    py = environment(mode)
    cmd = [py, "-m", "scripts.live_foley"]
    if mode == "camera":
        cmd += ["--camera", str(args.camera_index)]
        print("Camera preview stays local. Start with hands apart and both feet in frame.")
    else:
        cmd += ["--pose", str(SAMPLE)]
    if mode == "export":
        cmd += ["--export", str(args.output)]
    else:
        print("0 Auto   1 Clap   2 Walk   3 Run   4 Land   5 Cloth   F Forecast   M Mute   Q Quit")
        if args.device is not None:
            cmd += ["--device", str(args.device)]
    if args.contacts_only:
        cmd.append("--contacts-only")
    print("Starting", mode, flush=True)
    subprocess.run(cmd, check=True)
    if mode == "export":
        verify(args.output.with_suffix(".wav"))


if __name__ == "__main__":
    try:
        main()
    except (EOFError, KeyboardInterrupt):
        raise SystemExit(130)
    except subprocess.CalledProcessError as error:
        print("Check the messages above. Option 3 runs without camera, display or audio hardware.")
        raise SystemExit(error.returncode)
