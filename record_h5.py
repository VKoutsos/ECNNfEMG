"""
Record fixed-length raw Myo EMG to HDF5, no cues, labels or processing.
Press Enter to start each recording; you perform the movements yourself.

    python record_h5.py --participant alice --names fist flexion extension mix

Each recording is saved to  recordings_h5/<participant>/<date>/<name>_<NN>.h5  with:
    emg   (2000, 8) float32   raw EMG, int8 range
    t     (2000,)   float64   per-sample epoch timestamp (myo_io.clock)
    attrs fs, duration_s, name, participant, t_start
"""
import argparse
import asyncio
import datetime
import os

import h5py
import numpy as np

from myo_io import FS, MyoBLE


class Collector:
    def __init__(self):
        self.t, self.emg = [], []

    def __call__(self, t, x):
        self.t.append(t)
        self.emg.append(x)


def beep(freq, ms):
    try:
        import winsound
        winsound.Beep(freq, ms)
    except Exception:
        print("\a", end="", flush=True)


async def main(args):
    n_total = int(args.duration * FS)
    folder = os.path.join(args.out, args.participant, datetime.date.today().isoformat())
    os.makedirs(folder, exist_ok=True)

    myo = MyoBLE(args.myo_name)
    await myo.connect()
    col = Collector()
    await myo.start(col)   # stream runs continuously; each recording is a slice
    try:
        for name in args.names:
            for _ in range(args.repeats):
                idx = len([f for f in os.listdir(folder) if f.startswith(name + "_")]) + 1
                await asyncio.get_running_loop().run_in_executor(
                    None, input, f"\n[{name} #{idx}] Press Enter to record {args.duration:g} s... ")
                start = len(col.t)
                beep(1200, 200)
                print("  recording...", flush=True)
                while len(col.t) < start + n_total:
                    await asyncio.sleep(0.01)
                beep(600, 200)
                emg = np.array(col.emg[start:start + n_total], dtype=np.float32)
                t = np.array(col.t[start:start + n_total], dtype=np.float64)
                path = os.path.join(folder, f"{name}_{idx:02d}.h5")
                with h5py.File(path, "w") as f:
                    f.create_dataset("emg", data=emg, compression="gzip")
                    f.create_dataset("t", data=t)
                    f.attrs.update(fs=FS, duration_s=args.duration, name=name,
                                   participant=args.participant, t_start=float(t[0]))
                print(f"  saved {path}  (max timestamp gap {np.diff(t).max() * 1000:.0f} ms)")
    finally:
        await myo.stop()
        await myo.disconnect()


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--participant", required=True)
    p.add_argument("--names", nargs="+", default=["fist", "flexion", "extension", "mix"],
                   help="file name prefix per recording set")
    p.add_argument("--repeats", type=int, default=1, help="recordings per name")
    p.add_argument("--duration", type=float, default=10.0)
    p.add_argument("--out", default="recordings_h5")
    p.add_argument("--myo-name", default="Myo")
    asyncio.run(main(p.parse_args()))
