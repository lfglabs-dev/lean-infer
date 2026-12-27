"""Generate linfer_cuda_ptx.h and linfer_resident_ptx.h from the checked-in kernels at build time."""
from hashlib import sha256
import os
from pathlib import Path
import subprocess
import sys
import tempfile

# source, SHA-256, C array, GPU target flags, entry points that must exist
MODULES = [
    ("projection.cu", "f4496ed1ae4f2147ba242ac7fbdaa17db757f47cfab3f07541b2489c3961b311", "linfer_cuda_ptx",
     ["--cuda-gpu-arch=sm_75", "-ffp-contract=off"], [b"linfer_projection", b"linfer_grouped_projection"]),
    ("resident.cu", "990847d2cd8f4f40b39b0c8266d53c690c9808643fb52e91d6a9755d70bf59b3", "linfer_resident_ptx",
     ["--cuda-gpu-arch=sm_90", "-Xclang", "-target-feature", "-Xclang", "+ptx80", "-ffp-contract=off", "-std=c++17"],
     [b"_Z6k_gemmILi4ELi1EEv4Jobs", b"_Z7k_hpickPKfPKiiPi", b"_Z5k_hupILi4EEvPKfS1_3MatiPfP2QAS5_", b"_Z8k_repackILi7EEvPh"]),
]


def embed(directory):
    directory.mkdir(parents=True, exist_ok=True)
    digests = {}
    for name, digest, array, flags, entries in MODULES:
        source = Path(__file__).with_name(name).read_bytes()
        if sha256(source).hexdigest() != digest:
            raise ValueError(f"unrecognized {name}")
        # Compile exactly the bytes checked above. No runtime PTX path.
        # Even -nocudainc -nocudalib lets Clang diagnose an unrelated host SDK.
        with tempfile.TemporaryDirectory() as empty:
            argv = [os.getenv("CUDA_CLANG", "clang++"), "-x", "cuda", "--cuda-device-only",
                    f"--cuda-path={empty}", "-nocudainc", "-nocudalib", *flags,
                    "-Wall", "-Wextra", "-Werror", "-O3", "-S", "-", "-o", "-"]
            ptx = subprocess.check_output(argv, input=source)
        if any(b".entry " + e + b"(" not in ptx for e in entries) or b"\0" in ptx:
            raise ValueError(f"unexpected PTX output for {name}")
        with (directory / f"{array}.h").open("x", encoding="ascii") as output:
            output.write(f"static const unsigned char {array}[] = {{\n")
            for i in range(0, len(ptx), 32):
                output.write(",".join(map(str, ptx[i:i+32])) + ",\n")
            output.write("0};\n")
        digests[name] = sha256(ptx).hexdigest()
    return digests


if __name__ == "__main__":
    if len(sys.argv) != 2:
        sys.exit("usage: python3 cuda/embed.py NEW_INCLUDE_DIR")
    for name, digest in embed(Path(sys.argv[1])).items():
        print(f"{name} ptx_sha256={digest}")
