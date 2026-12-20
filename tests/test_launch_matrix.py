"""CPU-only integration checks: execute real shell launchers with a fake Python."""
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]

class LaunchMatrix(unittest.TestCase):
    def test_six_launchers_and_seed_queue(self):
        with tempfile.TemporaryDirectory() as tmp:
            work = Path(tmp)
            shutil.copytree(ROOT / "sh", work / "sh")
            # Launcher now checks real entrypoint existence; fake only interpreter.
            (work / "research_run.py").touch()
            factory = work / "models/vmunet/research_261220/factory.py"
            factory.parent.mkdir(parents=True)
            factory.touch()
            bin_dir = work / "bin"
            bin_dir.mkdir()
            fake = bin_dir / "python"
            fake.write_text("#!/bin/bash\nprintf '%s\\0' \"$@\" >>\"$CAPTURE\"\nprintf '\\n' >>\"$CAPTURE\"\n")
            fake.chmod(0o755)
            capture = work / "argv"
            env = dict(os.environ, PATH=str(bin_dir)+os.pathsep+os.environ["PATH"],
                       SKIP_CONDA="1", FOREGROUND="1", CAPTURE=str(capture),
                       CUDA_VISIBLE_DEVICES="0", SEED="17", BATCH_SIZE="3", MAX_EPOCHS="4",
                       IMG_SIZE="224", T_MAX="12", BASE_LR=".0003", NUM_WORKERS="2",
                       DATA_ROOT="/data with space", CHECKPOINT="/checkpoint with space.pth",
                       RUN_DIR="/run with space", SAVE_PNG="0", TOP_N_ENABLED="0",
                       use_module1="1", use_module2="0", MODULE1_GAIN="0.2")
            for dataset in ("synapse","isic17","isic18"):
                for mode in ("train","test"):
                    capture.write_bytes(b"")
                    subprocess.run(["bash",f"sh/start_{mode}_{dataset}.sh"],cwd=work,env=env,check=True,capture_output=True)
                    args=capture.read_bytes().decode().strip("\n").split("\0")[:-1]
                    self.assertEqual(args[4:6],[mode,dataset])
                    for flag,val in (("--seed","17"),("--batch-size","3"),("--epochs","4"),
                                     ("--img-size","224"),("--t-max","12"),("--lr",".0003"),
                                     ("--num-workers","2"),("--data-root","/data with space"),
                                     ("--checkpoint","/checkpoint with space.pth"),("--run-dir","/run with space"),
                                     ("--save-png","0"),("--use_module1","1"),("--use_module2","0"),("--module1-gain","0.2")):
                        self.assertEqual(args[args.index(flag)+1],val)
            for log in (work/"logs").glob("*.exit"):
                self.assertEqual(log.read_text().strip(),"0")
            capture.write_bytes(b"")
            subprocess.run(["bash","sh/run_seed_queue.sh","synapse","7","9"],cwd=work,env=env,check=True,capture_output=True)
            lines=capture.read_bytes().decode().splitlines()
            self.assertEqual(len(lines),2)
            for line,seed in zip(lines,("7","9")):
                args=line.split("\0")
                self.assertEqual(args[args.index("--seed")+1],seed)

    def test_conda_override_derives_prefix(self):
        with tempfile.TemporaryDirectory() as tmp:
            base=Path(tmp)/"different conda"
            (base/"bin").mkdir(parents=True)
            (base/"etc/profile.d").mkdir(parents=True)
            conda=base/"bin/conda"; conda.touch(); conda.chmod(0o755)
            (base/"etc/profile.d/conda.sh").touch()
            env=dict(os.environ,CONDA_BASE=str(base),CONDA_ENV_NAME="experiment",CONDA_ENV_PREFIX="")
            result=subprocess.run(["bash","-c",'set -eu; source sh/env_config.sh; source sh/_conda_env.sh; vmunet_resolve_conda; printf "%s" "$CONDA_ENV_PREFIX"'],
                                  cwd=ROOT,env=env,check=True,capture_output=True,text=True)
            self.assertTrue(result.stdout.endswith(str(base/"envs/experiment")))
