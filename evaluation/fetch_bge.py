"""Download pinned public BGE weights into the ignored local project cache."""
from hashlib import sha256
from pathlib import Path
from urllib.request import urlopen

ROOT = Path(__file__).resolve().parents[1] / ".tools" / "models"
PINS = {
    "small": ("5c38ec7c405ec4b44b94cc5a9bb96e735b38267a",
              "3c9f31665447c8911517620762200d2245a2518d6e7208acc78cd9db317e21ad"),
    "base": ("a5beb1e3e68b9ab74eb54cfd186867f64f240e1a",
             "c7c1988aae201f80cf91a5dbbd5866409503b89dcaba877ca6dba7dd0a5167d7"),
}
FILES = ("config.json", "config_sentence_transformers.json", "modules.json",
         "sentence_bert_config.json", "1_Pooling/config.json", "special_tokens_map.json",
         "tokenizer.json", "tokenizer_config.json", "vocab.txt", "model.safetensors")


def fetch(key):
    revision, expected = PINS[key]
    fetch_files(f"BAAI/bge-{key}-en-v1.5", revision, expected, FILES)


def fetch_files(repo, revision, expected, files):
    for filename in files:
        target = ROOT / revision / filename
        if target.exists() and (filename != "model.safetensors" or
                                sha256(target.read_bytes()).hexdigest() == expected):
            continue
        target.parent.mkdir(parents=True, exist_ok=True)
        url = f"https://huggingface.co/{repo}/resolve/{revision}/{filename}"
        tmp = target.with_name(filename + ".part")
        digest = sha256()
        print(repo, filename, flush=True)
        with urlopen(url, timeout=120) as response, tmp.open("wb") as out:
            while block := response.read(1024 * 1024):
                digest.update(block)
                out.write(block)
        if filename == "model.safetensors" and digest.hexdigest() != expected:
            raise ValueError("Unexpected model SHA-256")
        tmp.replace(target)


if __name__ == "__main__":
    for key in PINS:
        fetch(key)
