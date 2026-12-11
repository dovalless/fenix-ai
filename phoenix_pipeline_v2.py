"""Reproducible notebook pipeline. Imports GPU libraries only in GPU stages."""
import array
import csv
import gzip
import hashlib
import io
import json
import math
import os
from pathlib import Path
import platform
import random
import re
import shutil
import sys
import time
import unicodedata
from collections import Counter
from urllib.parse import urlsplit

VERSION = "2.0"
SPLITS = ("train", "validation", "test")


def digest(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda: f.read(8 * 1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def save_json(path, obj):
    path = Path(path)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, ensure_ascii=False, indent=2), encoding="utf-8")
    tmp.replace(path)


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def records(path):
    with gzip.open(path, "rt", encoding="utf-8") as f:
        for line_number, line in enumerate(f, 1):
            if not line.strip():
                continue
            row = json.loads(line)
            if not isinstance(row, dict):
                raise ValueError(f"{path}:{line_number}: JSON no es un objeto")
            yield row


def identity(obj):
    return hashlib.sha256(json.dumps(obj, sort_keys=True).encode()).hexdigest()


def configure(base, source_dir, rights_csv, session="general_pilot_v2", **overrides):
    """Persist explicit run selection; refuse changing an existing session."""
    base = Path(base).resolve()
    if not re.fullmatch(r"[A-Za-z0-9_-]+", session):
        raise ValueError("session debe ser un nombre sin rutas")
    cfg = dict(version=VERSION, base=str(base), source_dir=str(Path(source_dir).resolve()),
               rights_csv=str(Path(rights_csv).resolve()), session=session, seed=2026,
               vocab_size=32768, seq_len=512, batch_size=1, accumulation=8,
               max_steps=1000, save_every=100, eval_blocks=64,
               learning_rate=3e-4, warmup_steps=100, min_lr_ratio=0.1,
               d_model=512, n_layers=8, n_heads=8, n_kv_heads=2,
               intermediate_size=1408)
    unknown = set(overrides) - (set(cfg) | {'checkpoint_root','report_root'})
    if unknown:
        raise ValueError(f"Configuraciones desconocidas: {unknown}")
    cfg.update(overrides)
    for key in ("seq_len", "batch_size", "accumulation", "max_steps", "save_every", "eval_blocks"):
        if cfg[key] <= 0:
            raise ValueError(f"{key} debe ser positivo")
    run = base / "training" / "pipeline_v2" / session
    run.mkdir(parents=True, exist_ok=True)
    target = run / "config.json"
    if target.exists() and read_json(target) != cfg:
        raise RuntimeError("Esta sesión ya tiene otra configuración. Usa otro nombre de sesión.")
    save_json(target, cfg)
    print("Sesión explícita:", run)
    print("Piloto, no entrenamiento general completo. Tokens objetivo:",
          cfg["seq_len"] * cfg["batch_size"] * cfg["accumulation"] * cfg["max_steps"])
    return run


def normalized(text):
    return " ".join(unicodedata.normalize("NFKC", text).casefold().split())


def gzip_writer(path):
    return io.TextIOWrapper(gzip.GzipFile(filename=str(path),mode='wb',mtime=0),encoding='utf-8')


def checkpoint_directory(run):
    cfg=read_json(Path(run)/'config.json')
    return Path(cfg['checkpoint_root']) if cfg.get('checkpoint_root') else Path(run)/'checkpoints'


def save_evaluation(run,name,report):
    save_json(Path(run)/name,report)
    cfg=read_json(Path(run)/'config.json')
    if cfg.get('report_root'):
        target=Path(cfg['report_root']);target.mkdir(parents=True,exist_ok=True)
        save_json(target/name,report)


def source_group(row, content_hash):
    # Keep all documents from one known repository/domain in one split.
    provenance = row.get('provenance')
    if (isinstance(provenance, dict)
        and provenance.get('collection_policy') == 'publisher-selection-v1'
        and provenance.get('split_group')):
        # Dataset URLs identify publishers, not article domains; don't put every HF row in one split.
        # Same prompt/parallel source sentence shares a split across responses and target languages.
        return 'published-question:' + str(provenance['split_group'])
    for key in ("repository", "repo", "repo_name"):
        if isinstance(row.get(key), str) and row[key].strip():
            return "repo:" + row[key].strip().lower()
    for key in ("url", "source_url"):
        value = row.get(key)
        if isinstance(value, str):
            host = urlsplit(value).hostname
            if host:
                return "domain:" + host.lower()
    return "content:" + content_hash


def check_artifact(run, stage):
    root = Path(run) / stage
    report = read_json(root / "manifest.json")
    for name, expected in report["hashes"].items():
        if digest(root / name) != expected:
            raise RuntimeError(f"Integridad inválida: {root / name}")
    return root, report


def prepare(run):
    """Build selected corpus only after evidence and reviewed SHA256 match."""
    run = Path(run)
    cfg = read_json(run / "config.json")
    source = Path(cfg["source_dir"])
    files = sorted(p for p in source.glob("approved_*.jsonl.gz") if "unknown" not in p.name)
    if not files:
        raise RuntimeError("La carpeta explícita no contiene approved_*.jsonl.gz")
    automated_policy = Path(cfg['rights_csv']).suffix == '.json'
    if automated_policy:
        policy_path = Path(cfg['rights_csv'])
        policy = read_json(policy_path)
        if policy.get('type') != 'publisher-selection-v1':
            raise RuntimeError('Unknown automatic publisher selection policy')
        allowed = {'CohereLabs/aya_dataset':'apache-2.0','openai/gsm8k':'mit',
            'nvidia/OpenCodeGeneticInstruct':'cc-by-4.0','google-research-datasets/mbpp':'cc-by-4.0',
            'google/smol':'cc-by-4.0','PleIAs/common_corpus':'cc0-1.0',
            'allenai/ai2_arc':'cc-by-sa-4.0'}
        package = policy_path.parent.resolve()
        for relative, expected in policy['hashes'].items():
            item = (package / relative).resolve()
            if not item.is_relative_to(package) or digest(item) != expected:
                raise RuntimeError('Publisher evidence package changed: ' + relative)
        review = {}
        for entry in policy['selected_files']:
            if allowed.get(entry['repository']) != entry['license']:
                raise RuntimeError('Source/condition not in the selected publisher registry')
            source_path = (package / entry['file_path']).resolve()
            evidence = read_json(package / entry['evidence_file'])
            if not source_path.is_relative_to(package) or evidence['revision'] != entry['revision'] or evidence['repository'] != entry['repository']:
                raise RuntimeError('Publisher evidence and selected data differ')
            relative = source_path.relative_to(Path(cfg['base'])).as_posix()
            review[relative] = dict(sha256=entry['sha256'], observed_license=entry['license'],
                evidence_url=entry['evidence_url'], review_date_utc=policy['created_at_utc'],
                selection_basis='published-license-policy; not legal certification')
    else:
        with Path(cfg["rights_csv"]).open(encoding="utf-8-sig", newline="") as f:
            rows = list(csv.DictReader(f))
        review = {r["file_path"].replace("\\", "/"): r for r in rows}
    selected = []
    pending = []
    for path in files:
        rel = path.relative_to(Path(cfg["base"])).as_posix()
        evidence = review.get(rel, {})
        if not automated_policy and (evidence.get("training_allowed", "").strip().lower() not in ("yes", "si", "sí")
            or evidence.get("decision", "").strip().lower() != "approved"
            or any(not evidence.get(k, "").strip() for k in
                   ("reviewer", "evidence_url", "observed_license", "review_date_utc", "sha256"))):
            pending.append(rel)
            continue
        if not evidence:
            raise RuntimeError('A file was not included in the selected policy: ' + rel)
        if digest(path) != evidence["sha256"].strip().lower():
            raise RuntimeError(f"El archivo cambió desde su revisión: {rel}")
        selected.append(dict(path=str(path), relative_path=rel, evidence=evidence))
    if pending:
        print("Archivos seleccionados pendientes:", *pending, sep="\n  ")
        raise RuntimeError("Completa evidencia solo del subconjunto seleccionado. No apruebes automáticamente.")
    rights_hash = digest(cfg["rights_csv"])
    target = run / "corpus"
    if target.exists():
        _, old = check_artifact(run, "corpus")
        if old["rights_matrix_sha256"] != rights_hash or old["sources"] != selected:
            raise RuntimeError("Cambió la selección o revisión. Usa otra sesión.")
        print("Corpus existente verificado:", target)
        return old
    tmp = run / "corpus.partial"
    if tmp.exists():
        raise RuntimeError(f"Preparación interrumpida en {tmp}. Usa otra sesión para reiniciar.")
    tmp.mkdir()
    counts, languages = Counter(), {k: Counter() for k in SPLITS}
    seen, paragraphs = set(), set()
    handles = {k: gzip_writer(tmp / f"{k}.jsonl.gz") for k in SPLITS}
    audit = (tmp / "exclusions.jsonl").open("w", encoding="utf-8")
    try:
        for entry in selected:
            for number, row in enumerate(records(entry["path"]), 1):
                text = row.get("text")
                if not isinstance(text, str) or not text.strip():
                    counts["empty"] += 1
                    continue
                norm = normalized(text)
                content_hash = hashlib.sha256(norm.encode()).hexdigest()
                # Conservative near-duplicate heuristic: a shared normalized 400-char prefix.
                # This is not full semantic/MinHash deduplication.
                prefix_hash = hashlib.sha256(norm[:400].encode()).hexdigest() if len(norm) >= 400 else None
                reason = "exact_normalized" if content_hash in seen else (
                    "shared_400_character_prefix" if prefix_hash and prefix_hash in paragraphs else None)
                if reason:
                    counts[reason] += 1
                    audit.write(json.dumps(dict(file=entry["relative_path"], line=number, reason=reason)) + "\n")
                    continue
                seen.add(content_hash)
                if prefix_hash:
                    paragraphs.add(prefix_hash)
                group = source_group(row, content_hash)
                bucket = int(hashlib.sha256(group.encode()).hexdigest()[:8], 16) % 100
                split = "train" if bucket < 96 else ("validation" if bucket < 98 else "test")
                # Preserve every original metadata field; add evidence references.
                row = dict(row)
                row["phoenix_v2"] = dict(source_file=entry["relative_path"], source_line=number,
                    reviewed_file_sha256=entry["evidence"]["sha256"], content_sha256=content_hash,
                    rights_matrix_sha256=rights_hash, split_group=group, split=split)
                handles[split].write(json.dumps(row, ensure_ascii=False) + "\n")
                counts[split] += 1
                languages[split][str(row.get("language", "unknown"))] += 1
            print("Procesado:", entry["relative_path"], flush=True)
    finally:
        for handle in handles.values():
            handle.close()
        audit.close()
    if any(counts[k] == 0 for k in SPLITS):
        raise RuntimeError("Algún split quedó vacío. Revisa las fuentes/grupos; no cambies el test para mejorar resultados.")
    report = dict(version=VERSION, counts=dict(counts), languages={k:dict(v) for k,v in languages.items()},
        sources=selected, rights_matrix_sha256=rights_hash, rights_review_recorded=not automated_policy,
        publisher_policy_applied=automated_policy,
        certification="technical evidence only", config_sha256=digest(run / "config.json"),
        deduplication="normalized exact + shared prefix; residual near-duplicates possible",
        hashes={p.name:digest(p) for p in tmp.iterdir() if p.is_file()})
    save_json(tmp / "manifest.json", report)
    tmp.replace(target)
    print("Corpus creado:", target, dict(counts))
    return report


def tokenizer_stage(run):
    from tokenizers import Tokenizer, models, pre_tokenizers, decoders, trainers
    run = Path(run)
    cfg = read_json(run / "config.json")
    corpus, _ = check_artifact(run, "corpus")
    target = run / "tokenizer"
    if target.exists():
        return check_artifact(run, "tokenizer")[1]
    tmp = run / "tokenizer.partial"
    tmp.mkdir()
    tokenizer = Tokenizer(models.BPE(unk_token="<unk>"))
    tokenizer.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tokenizer.decoder = decoders.ByteLevel()
    trainer = trainers.BpeTrainer(vocab_size=cfg["vocab_size"], min_frequency=2,
        initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
        special_tokens=["<pad>", "<unk>", "<bos>", "<eos>"])
    tokenizer.train_from_iterator((r["text"] for r in records(corpus / "train.jsonl.gz")), trainer=trainer)
    probes = ["Español: pingüino", "English text", "Olá ação", "中文测试", "日本語", "العربية", "🙂", "def f(x):\n    return x + 1"]
    for probe in probes:
        encoded = tokenizer.encode(probe)
        if tokenizer.token_to_id("<unk>") in encoded.ids or tokenizer.decode(encoded.ids) != probe:
            raise RuntimeError("El tokenizador no conserva el texto de prueba")
    tokenizer.save(str(tmp / "tokenizer.json"))
    report = dict(vocab_size=tokenizer.get_vocab_size(), train_only=True,
                  roundtrip_probes=len(probes), corpus_manifest_sha256=digest(corpus / "manifest.json"),
                  hashes={"tokenizer.json":digest(tmp / "tokenizer.json")})
    save_json(tmp / "manifest.json", report)
    tmp.replace(target)
    print("Tokenizador:", target, report["vocab_size"])
    return report


def tokenize_stage(run):
    from tokenizers import Tokenizer
    run = Path(run)
    corpus, _ = check_artifact(run, "corpus")
    tokdir, _ = check_artifact(run, "tokenizer")
    if (run / "tokens").exists():
        return check_artifact(run, "tokens")[1]
    tok = Tokenizer.from_file(str(tokdir / "tokenizer.json"))
    if tok.get_vocab_size() > 65536:
        raise ValueError("El vocabulario excede uint16")
    tmp = run / "tokens.partial"
    tmp.mkdir()
    stats = {}
    for split in SPLITS:
        langs, ndoc, ntok = {}, 0, 0
        with (tmp / f"{split}.bin").open("wb") as out:
            for row in records(corpus / f"{split}.jsonl.gz"):
                ids = tok.encode(row["text"], add_special_tokens=False).ids + [tok.token_to_id("<eos>")]
                buf = array.array("H", ids)
                if sys.byteorder != "little":
                    buf.byteswap()
                buf.tofile(out)
                ndoc += 1
                ntok += len(ids)
                lang = str(row.get("language", "unknown"))
                item = langs.setdefault(lang, dict(documents=0, tokens=0, characters=0))
                item["documents"] += 1
                item["tokens"] += len(ids)
                item["characters"] += len(row["text"])
        stats[split] = dict(documents=ndoc, tokens=ntok, languages=langs)
        print(split, stats[split]["documents"], "documentos", ntok, "tokens", flush=True)
    report = dict(dtype="<u2", splits=stats, tokenizer_sha256=digest(tokdir / "tokenizer.json"),
        corpus_manifest_sha256=digest(corpus / "manifest.json"),
        hashes={p.name:digest(p) for p in tmp.iterdir() if p.is_file()})
    save_json(tmp / "manifest.json", report)
    tmp.replace(run / "tokens")
    return report


def training_config(cfg, vocab):
    return dict(vocab_size=vocab, d_model=cfg["d_model"], n_layers=cfg["n_layers"],
        n_heads=cfg["n_heads"], n_kv_heads=cfg["n_kv_heads"], intermediate_size=cfg["intermediate_size"],
        max_seq_len=cfg["seq_len"], norm_eps=1e-5, rope_theta=10000.0)


def train_stage(run, allow_cpu_test=False, model_config=None):
    import numpy as np
    import torch
    from phoenix_model_v2 import PhoenixAI
    run = Path(run)
    cfg = read_json(run / "config.json")
    tokens, token_report = check_artifact(run, "tokens")
    tokdir, tok_report = check_artifact(run, "tokenizer")
    corpus, _ = check_artifact(run, "corpus")
    if token_report["tokenizer_sha256"] != digest(tokdir / "tokenizer.json"):
        raise RuntimeError("El tokenizador y los IDs no coinciden")
    if token_report["corpus_manifest_sha256"] != digest(corpus / "manifest.json"):
        raise RuntimeError("Cambió el corpus después de tokenizar")
    if not torch.cuda.is_available() and not allow_cpu_test:
        raise RuntimeError("PASO 8 requiere GPU. Las celdas anteriores sí funcionan en CPU.")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    random.seed(cfg["seed"]); np.random.seed(cfg["seed"]); torch.manual_seed(cfg["seed"])
    if device.type == "cuda":
        torch.cuda.manual_seed_all(cfg["seed"])
    mc = model_config or training_config(cfg, tok_report["vocab_size"])
    model = PhoenixAI(mc).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=cfg["learning_rate"], weight_decay=0.1)
    amp_dtype = torch.bfloat16 if device.type == "cuda" and torch.cuda.is_bf16_supported() else torch.float16
    scaler = torch.amp.GradScaler("cuda", enabled=device.type == "cuda" and amp_dtype == torch.float16)
    # Use the ephemeral Colab disk for random reads; Drive remains the persistent source.
    already_local = tokens.resolve().is_relative_to(Path('/content').resolve()) and not tokens.resolve().is_relative_to(Path('/content/drive').resolve())
    cache_root = tokens if already_local else (
        (Path('/content/phoenix_token_cache') if device.type == 'cuda' else run / 'cpu_test_cache')
        / token_report['hashes']['train.bin'][:16])
    cache_root.mkdir(parents=True, exist_ok=True)
    for split in ('train', 'validation'):
        cached = cache_root / f'{split}.bin'
        expected = token_report['hashes'][f'{split}.bin']
        if not cached.exists() or digest(cached) != expected:
            temporary = cached.with_suffix('.partial')
            shutil.copyfile(tokens / f'{split}.bin', temporary)
            if digest(temporary) != expected:
                raise RuntimeError('La copia local de tokens está dañada')
            temporary.replace(cached)
    data = {k:np.memmap(cache_root / f"{k}.bin", dtype="<u2", mode="r") for k in ("train", "validation")}
    seq, batch_size = cfg["seq_len"], cfg["batch_size"]
    if any(len(v) <= seq for v in data.values()):
        raise RuntimeError("Split demasiado pequeño para la longitud configurada")
    train_rng = np.random.default_rng(cfg["seed"])
    root = checkpoint_directory(run)
    root.mkdir(parents=True,exist_ok=True)
    last = root / "last.pt"
    signature = identity(dict(cfg=cfg, model=mc, tokens_manifest=digest(tokens / "manifest.json"),
                              model_code=digest(Path(__file__).with_name("phoenix_model_v2.py"))))
    step, best = 0, float("inf")
    if last.exists():
        ck = torch.load(last, map_location=device, weights_only=False)  # our own trusted checkpoint only
        if ck["signature"] != signature:
            raise RuntimeError("Checkpoint de otra configuración/datos/código. Usa otra sesión.")
        model.load_state_dict(ck["model"]); opt.load_state_dict(ck["optimizer"])
        scaler.load_state_dict(ck["scaler"])
        train_rng.bit_generator.state = ck["numpy_generator"]
        random.setstate(ck["python_rng"])
        np.random.set_state(ck["numpy_global_rng"])
        torch.set_rng_state(ck["torch_rng"].cpu())
        if device.type == "cuda" and ck["cuda_rng"] is not None:
            torch.cuda.set_rng_state_all([v.cpu() for v in ck["cuda_rng"]])
        step, best = ck["step"], ck["best"]
    def get_batch(arr, rng):
        starts = rng.integers(0, len(arr)-seq, size=batch_size)
        x = np.stack([arr[s:s+seq] for s in starts]).astype(np.int64)
        y = np.stack([arr[s+1:s+seq+1] for s in starts]).astype(np.int64)
        return torch.from_numpy(x).to(device), torch.from_numpy(y).to(device)
    def validation():
        rng = np.random.default_rng(111)  # fixed validation, independent of training RNG
        values = []
        model.eval()
        with torch.inference_mode():
            for _ in range(cfg["eval_blocks"]):
                x,y = get_batch(data["validation"], rng)
                with torch.autocast(device.type, dtype=amp_dtype, enabled=device.type == "cuda"):
                    values.append(float(model(x, labels=y)["loss"]))
        model.train()
        return sum(values)/len(values)
    def checkpoint(current, val):
        nonlocal best
        improved = val < best
        best = min(best, val)
        obj = dict(model=model.state_dict(), optimizer=opt.state_dict(), scaler=scaler.state_dict(),
            model_config=mc, signature=signature, step=current, best=best, validation_loss=val,
            numpy_generator=train_rng.bit_generator.state, python_rng=random.getstate(),
            numpy_global_rng=np.random.get_state(), torch_rng=torch.get_rng_state(),
            cuda_rng=torch.cuda.get_rng_state_all() if device.type == "cuda" else None)
        tmp = root / "last.partial"
        torch.save(obj, tmp); tmp.replace(last)
        if improved:
            tmp = root / "best.partial"
            # Best is inference-only; keep optimizer/RNG only once, in last.pt.
            best_payload={k:obj[k] for k in ('model','model_config','signature','step','best','validation_loss')}
            torch.save(best_payload, tmp); tmp.replace(root / "best.pt")
    save_json(root / "environment.json", dict(python=sys.version, torch=torch.__version__,
        numpy=np.__version__, device=str(device), gpu=torch.cuda.get_device_name() if device.type == "cuda" else None,
        config=cfg, signature=signature, exact_cross_hardware_reproducibility=False))
    model.train()
    print("Dispositivo:", device, "| inicio:", step, "| objetivo:", cfg["max_steps"], flush=True)
    start_time = time.perf_counter()
    for step in range(step+1, cfg["max_steps"]+1):
        warm = min(1.0, step/max(1, cfg["warmup_steps"]))
        progress = max(0.0, min(1.0, (step-cfg["warmup_steps"])/max(1, cfg["max_steps"]-cfg["warmup_steps"])))
        lr = cfg["learning_rate"] * warm * (cfg["min_lr_ratio"] + (1-cfg["min_lr_ratio"])*0.5*(1+math.cos(math.pi*progress)))
        for group in opt.param_groups:
            group["lr"] = lr
        opt.zero_grad(set_to_none=True)
        losses = []
        for _ in range(cfg["accumulation"]):
            x,y = get_batch(data["train"], train_rng)
            with torch.autocast(device.type, dtype=amp_dtype, enabled=device.type == "cuda"):
                loss = model(x, labels=y)["loss"]
            if not torch.isfinite(loss):
                raise FloatingPointError("Loss no finita; usa el último checkpoint válido")
            scaler.scale(loss/cfg["accumulation"]).backward()
            losses.append(float(loss.detach()))
        scaler.unscale_(opt)
        norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        if not torch.isfinite(norm):
            raise FloatingPointError("Gradiente no finito. El último checkpoint se conserva.")
        scaler.step(opt); scaler.update()
        if step == 1 or step % cfg["save_every"] == 0 or step == cfg["max_steps"]:
            val = validation()
            if not math.isfinite(val):
                raise FloatingPointError("Validación no finita")
            checkpoint(step, val)
            print(dict(step=step, train_loss=sum(losses)/len(losses), validation_loss=val,
                       lr=lr, elapsed_seconds=round(time.perf_counter()-start_time,1)), flush=True)
    print("Checkpoint:", root / "best.pt")
    return str(root / "best.pt")


def evaluate_stage(run, max_blocks=512):
    import numpy as np
    import torch
    from phoenix_model_v2 import PhoenixAI
    run = Path(run)
    tokens, _ = check_artifact(run, "tokens")
    best_path=checkpoint_directory(run)/'best.pt'
    ck = torch.load(best_path, map_location="cpu", weights_only=False)
    model = PhoenixAI(ck["model_config"]).eval()
    model.load_state_dict(ck["model"])
    arr = np.memmap(tokens / "test.bin", dtype="<u2", mode="r")
    seq = ck["model_config"]["max_seq_len"]
    starts = list(range(0, len(arr)-seq, seq))
    if not starts:
        raise RuntimeError("Test demasiado pequeño")
    # Uniform deterministic coverage; report exactly the coverage actually measured.
    starts = [starts[i] for i in np.linspace(0,len(starts)-1,min(max_blocks,len(starts)),dtype=int)]
    loss = 0.0
    with torch.inference_mode():
        for s in starts:
            x = torch.tensor(np.array(arr[s:s+seq],dtype=np.int64)).unsqueeze(0)
            y = torch.tensor(np.array(arr[s+1:s+seq+1],dtype=np.int64)).unsqueeze(0)
            loss += float(model(x,labels=y)["loss"])
    loss /= len(starts)
    from tokenizers import Tokenizer
    tokenizer = Tokenizer.from_file(str(run / "tokenizer/tokenizer.json"))
    per_language = {}
    for row in records(run / "corpus/test.jsonl.gz"):
        lang = str(row.get("language", "unknown"))
        stats = per_language.setdefault(lang, dict(nll=0.0, tokens=0, documents=0))
        if stats["documents"] >= 16:
            continue
        ids = tokenizer.encode(row["text"], add_special_tokens=False).ids + [tokenizer.token_to_id("<eos>")]
        ids = ids[:seq+1]
        if len(ids)<2:
            continue
        with torch.inference_mode():
            x=torch.tensor([ids[:-1]]); y=torch.tensor([ids[1:]])
            stats["nll"] += float(model(x,labels=y)["loss"])*(len(ids)-1)
        stats["tokens"] += len(ids)-1; stats["documents"] += 1
    report = dict(test_loss=loss, perplexity=math.exp(min(loss,50)),
        tested_tokens=len(starts)*seq, available_test_tokens=len(arr),
        per_language={k:dict(**v, loss=v["nll"]/v["tokens"] if v["tokens"] else None) for k,v in per_language.items()},
        platform=platform.platform(), machine=platform.machine(), threads=torch.get_num_threads(),
        checkpoint_sha256=digest(best_path),
        semantic_quality_certified=False)
    save_evaluation(run,'evaluation.json',report)
    print(json.dumps(report,ensure_ascii=False,indent=2))
    return report


def demo_stage(run, prompt="Explica qué es una función en Python.", max_new_tokens=64):
    import torch
    from tokenizers import Tokenizer
    from phoenix_model_v2 import PhoenixAI
    run=Path(run)
    ck=torch.load(checkpoint_directory(run)/'best.pt',map_location="cpu",weights_only=False)
    tok=Tokenizer.from_file(str(run / "tokenizer/tokenizer.json"))
    model=PhoenixAI(ck["model_config"]).eval(); model.load_state_dict(ck["model"])
    ids=tok.encode(prompt,add_special_tokens=False).ids
    if not ids:
        raise ValueError("Prompt vacío")
    maximum=ck["model_config"]["max_seq_len"]
    if len(ids)+max_new_tokens>maximum:
        raise ValueError(f"Prompt+respuesta exceden contexto {maximum}; acorta ambos")
    durations=[]; generated=[]; cache=None
    x=torch.tensor([ids],dtype=torch.long)
    with torch.inference_mode():
        for _ in range(max_new_tokens):
            t=time.perf_counter()
            out=model(x,past_key_values=cache,use_cache=True,last_only=True)
            token=int(out["logits"][0,-1].argmax())
            durations.append(time.perf_counter()-t)
            cache=out["past_key_values"]
            generated.append(token)
            if token==tok.token_to_id("<eos>"):
                break
            x=torch.tensor([[token]],dtype=torch.long)
    report=dict(machine=platform.machine(), prompt_tokens=len(ids), generated_tokens=len(generated),
        first_token_ms=durations[0]*1000,
        decode_tokens_per_second=(len(durations)-1)/sum(durations[1:]) if len(durations)>1 else None,
        peak_memory_bytes=None, energy_joules=None, quantized=False)
    print("Respuesta del modelo base (aún sin ajuste de instrucciones):\n",tok.decode(generated))
    print("Medición real de generación:",report)
    save_evaluation(run,'generation_benchmark.json',report)
    return report
