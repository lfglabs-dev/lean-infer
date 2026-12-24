"""Generate linfer_resident_spv.h from vulkan/resident.comp at build time."""
from hashlib import sha256
import os
from pathlib import Path
import struct
import subprocess
import sys
import tempfile

SHA256 = "fa53d0a0dd5baec0015dd39e058cd3d88684e1a6bb78df9afdcce341dbc4b21f"
# The order is the order of VKernel in resident.h, followed by gemm[bits][segments][tokens],
# split[all, high nibbles][segments][tokens] and hscan[tokens].
KERNELS = ["quant", "hnorm", "siluq", "hmix", "swiglu", "inject", "delta", "kv", "attn", "expert2", "expert3", "moeout",
           "loadh", "plegate", "pleout", "bcast", "argmax", "copy", "hprep", "hthr", "hlist", "hexact", "hpick"]
MODULES = [(k, ["-DK_EXPERT", "-DSEG=4", f"-DXB={k[6:]}u"] if k.startswith("expert") else [f"-DK_{k.upper()}"]) for k in KERNELS]
MODULES += [(f"gemm_{b}_{s}_{n}", ["-DK_GEMM", f"-DBITS={b}", f"-DSEG={s}", f"-DNT={n}"])
            for b in (4, 8) for s in (1, 4, 8) for n in (1, 2, 3, 4, 8)]
MODULES += [(f"split_{h}_{s}_{n}", ["-DK_GEMM", "-DBITS=4", f"-DHALF={h}", f"-DSEG={s}", f"-DNT={n}"])
            for h in (1, 2) for s in (1, 8) for n in (1, 2, 3, 4, 8)]
MODULES += [(f"hscan_{n}", ["-DK_HSCAN", f"-DNT={n}"]) for n in (1, 2, 3, 4, 8)]


def embed(directory):
    source = Path(__file__).with_name("resident.comp").read_bytes()
    if sha256(source).hexdigest() != SHA256:
        raise ValueError("unrecognized resident.comp")
    directory.mkdir(parents=True, exist_ok=True)
    text, table, digest = [], [], sha256()
    with tempfile.TemporaryDirectory() as tmp:
        kernel, out = Path(tmp) / "resident.comp", Path(tmp) / "out.spv"
        kernel.write_bytes(source)  # compile exactly the bytes checked above
        for name, flags in MODULES:
            run = subprocess.run([os.getenv("GLSLANG", "glslangValidator"), "-V", "--target-env", "vulkan1.3", "-S", "comp",
                                  *flags, str(kernel), "-o", str(out)], stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
            if run.returncode:
                raise ValueError(f"{name}: {run.stdout.decode(errors='replace')}")
            code = out.read_bytes()
            out.unlink()
            if len(code) % 4 or code[:4] != b"\x03\x02\x23\x07":
                raise ValueError(f"unexpected SPIR-V output for {name}")
            digest.update(code)
            words = struct.unpack(f"<{len(code) // 4}I", code)
            text.append(f"static const unsigned linfer_spv_{name}[] = {{\n" + "".join(
                ",".join(map(str, words[i:i + 16])) + ",\n" for i in range(0, len(words), 16)) + "};\n")
            table.append(f"    {{ linfer_spv_{name}, sizeof linfer_spv_{name} }},\n")
    text.append("static const struct { const unsigned *code; unsigned long bytes; } linfer_resident_spv[] = {\n" + "".join(table) + "};\n")
    with (directory / "linfer_resident_spv.h").open("x", encoding="ascii") as output:
        output.write("".join(text))
    return digest.hexdigest()


if __name__ == "__main__":
    if len(sys.argv) != 2:
        sys.exit("usage: python3 vulkan/embed.py NEW_INCLUDE_DIR")
    print(f"resident.comp spv_sha256={embed(Path(sys.argv[1]))}")
